package client

import (
	"encoding/json"
	"errors"
	"fmt"
	"math/rand"
	"net/http"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	m "CRYPTO_TRADING_V2/models"
)

// Токен-бакет без внешних зависимостей: 600 req/5s на IP, берём 25 rps с запасом
type limiter struct {
	tokens chan struct{}
	stop   chan struct{}
	once   sync.Once
}

// Ограничивает частоту запросов к бирже.
func newLimiter(rps int) *limiter {
	l := &limiter{tokens: make(chan struct{}, rps), stop: make(chan struct{})}
	for i := 0; i < rps; i++ {
		l.tokens <- struct{}{}
	}
	go func() {
		t := time.NewTicker(time.Second / time.Duration(rps))
		defer t.Stop()
		for {
			select {
			case <-l.stop:
				return
			case <-t.C:
				select {
				case l.tokens <- struct{}{}:
				default:
				}
			}
		}
	}()
	return l
}

// Ждёт свободный запрос или закрытие клиента.
func (l *limiter) wait() bool {
	select {
	case <-l.stop:
		return false
	default:
	}
	select {
	case <-l.stop:
		return false
	case <-l.tokens:
		return true
	}
}

// Останавливает выдачу разрешений на запросы.
func (l *limiter) Close() { l.once.Do(func() { close(l.stop) }) }

// Загружает публичные данные Bybit с ограничением частоты.
type BybitClient struct {
	restRequests atomic.Int64
	baseURL      string
	httpClient   *http.Client
	maxRetries   int
	retryDelay   int // секунды
	lim          *limiter
}

// Настраивает соединения и повторные запросы.
func NewBybitClient() *BybitClient {
	return &BybitClient{
		baseURL: "https://api.bybit.com", // Для тестнета используй https://api-testnet.bybit.com
		httpClient: &http.Client{
			Timeout: 20 * time.Second,
			Transport: &http.Transport{
				MaxIdleConns:        64,
				MaxIdleConnsPerHost: 32, // Соединения для параллельных загрузок.
				IdleConnTimeout:     90 * time.Second,
			},
		},
		maxRetries: 5,
		retryDelay: 1,
		lim:        newLimiter(25),
	}
}

var errClientClosed = errors.New("bybit client is closed")

// Возвращает структуру полного ответа
func (c *BybitClient) doRequest(endpoint string, params map[string]string, result interface{}) error {
	var body []byte
	var status int
	var hdr http.Header
	var err error

	attempts := c.maxRetries
	for attempt := 0; attempt < attempts; attempt++ {
		if !c.lim.wait() {
			return errClientClosed
		}
		c.restRequests.Add(1)
		body, status, hdr, err = c.plugRequest(endpoint, params)

		if err == nil && status == 200 {
			// retCode 10006/10018 приезжают с HTTP 200 - их тоже надо ретраить
			var probe struct {
				RetCode int    `json:"retCode"`
				RetMsg  string `json:"retMsg"`
			}
			if e := json.Unmarshal(body, &probe); e != nil {
				return fmt.Errorf("bad json from %s: %w", endpoint, e)
			}
			if probe.RetCode != 10006 && probe.RetCode != 10018 {
				return json.Unmarshal(body, result)
			}
			err = fmt.Errorf("rate limited: %s (code %d)", probe.RetMsg, probe.RetCode)
		}

		// Клиентская ошибка (кроме 429) - сразу выходим
		if err == nil && status != 429 && status < 500 {
			break
		}
		if attempt == attempts-1 {
			break
		}

		delay := time.Duration(c.retryDelay<<attempt) * time.Second
		if hdr != nil {
			if reset := hdr.Get("X-Bapi-Limit-Reset-Timestamp"); reset != "" {
				if ms, e := strconv.ParseInt(reset, 10, 64); e == nil {
					if d := time.Until(time.UnixMilli(ms)); d > 0 && d < 30*time.Second {
						delay = d + 100*time.Millisecond
					}
				}
			}
		}
		timer := time.NewTimer(delay + time.Duration(rand.Intn(250))*time.Millisecond)
		select {
		case <-c.lim.stop:
			timer.Stop()
			return errClientClosed
		case <-timer.C:
		}
	}

	if err != nil {
		return fmt.Errorf("request failed after %d attempts: %w", attempts, err)
	}
	return fmt.Errorf("API HTTP error %d: %s", status, string(body))
}

// Возвращает структуру полного ответа
func (c *BybitClient) GetKlineR(category, symbol, interval string, start, end int64) (*m.OHLCVTResponse, error) {
	endpoint := "/v5/market/kline"

	params := map[string]string{
		"category": category,
		"symbol":   symbol,
		"interval": interval,                     // минуты
		"start":    strconv.FormatInt(start, 10), // миллисекунды
		"end":      strconv.FormatInt(end, 10),   // миллисекунды
		"limit":    "1000",
	}

	var data m.OHLCVTResponse
	err := c.doRequest(endpoint, params, &data)
	if err != nil {
		return nil, err
	} else if data.RetCode != 0 {
		return nil, fmt.Errorf("API error: %s (code: %d)", data.RetMsg, data.RetCode)
	}

	return &data, nil
}

// Возвращает статическую информацию пределённой монеты
func (c *BybitClient) GetCoinInfoR(symbol string) (*m.StatCoinResponse, error) {
	endpoint := "/v5/market/instruments-info"

	params := map[string]string{
		"category": "linear",
		"symbol":   symbol,
		"limit":    "3",
	}

	var data m.StatCoinResponse
	err := c.doRequest(endpoint, params, &data)
	if err != nil {
		return nil, err
	} else if data.RetCode != 0 {
		return nil, fmt.Errorf("API error: %s (code: %d)", data.RetMsg, data.RetCode)
	}

	return &data, nil
}

// Возвращает тикер определённой монеты
func (c *BybitClient) GetTickersR(symbol string) (*m.DynCoinsResponse, error) {
	endpoint := "/v5/market/tickers"

	params := map[string]string{
		"category": "linear",
		"symbol":   symbol,
	}

	var data m.DynCoinsResponse
	err := c.doRequest(endpoint, params, &data)
	if err != nil {
		return nil, err
	} else if data.RetCode != 0 {
		return nil, fmt.Errorf("API error: %s (code: %d)", data.RetMsg, data.RetCode)
	}

	return &data, nil
}

// Возвращает OI определённой монеты
func (c *BybitClient) GetOpenInterestR(symbol, interval string, start, end int64, cursor string) (*m.OpenInterestResponse, error) {
	params := map[string]string{
		"category":     "linear",
		"symbol":       symbol,
		"intervalTime": interval,
		"startTime":    strconv.FormatInt(start, 10),
		"endTime":      strconv.FormatInt(end, 10),
		"limit":        "200",
		"cursor":       cursor,
	}
	var data m.OpenInterestResponse
	if err := c.doRequest("/v5/market/open-interest", params, &data); err != nil {
		return nil, err
	} else if data.RetCode != 0 {
		return nil, fmt.Errorf("API error: %s (code: %d)", data.RetMsg, data.RetCode)
	}
	return &data, nil
}

// Возвращает соотношение держателей по монете
func (c *BybitClient) GetAccountRatioR(symbol, period string, start, end int64, cursor string) (*m.AccountRatioResponse, error) {
	params := map[string]string{
		"category":  "linear",
		"symbol":    symbol,
		"period":    period,
		"startTime": strconv.FormatInt(start, 10),
		"endTime":   strconv.FormatInt(end, 10),
		"limit":     "500",
		"cursor":    cursor,
	}
	var data m.AccountRatioResponse
	if err := c.doRequest("/v5/market/account-ratio", params, &data); err != nil {
		return nil, err
	} else if data.RetCode != 0 {
		return nil, fmt.Errorf("API error: %s (code: %d)", data.RetMsg, data.RetCode)
	}
	return &data, nil
}

// Возвращает PI определённой монеты
func (c *BybitClient) GetPremiumIndexR(symbol, interval string, start, end int64) (*m.PremiumIndexResponse, error) {
	params := map[string]string{
		"category": "linear",
		"symbol":   symbol,
		"interval": interval,
		"start":    strconv.FormatInt(start, 10),
		"end":      strconv.FormatInt(end, 10),
		"limit":    "1000",
	}
	var data m.PremiumIndexResponse
	if err := c.doRequest("/v5/market/premium-index-price-kline", params, &data); err != nil {
		return nil, err
	} else if data.RetCode != 0 {
		return nil, fmt.Errorf("API error: %s (code: %d)", data.RetMsg, data.RetCode)
	}
	return &data, nil
}

// Останавливает лимитер и закрывает простаивающие HTTP-соединения.
func (c *BybitClient) Close() {
	c.lim.Close()
	c.httpClient.CloseIdleConnections()
}
