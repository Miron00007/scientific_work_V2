package client

import (
	"bufio"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"sort"
	"strconv"
	"strings"

	ll "CRYPTO_TRADING_V2/lowlevel"
	m "CRYPTO_TRADING_V2/models"
)

var errNoCandles = errors.New("биржа не отдала ни одной свечи")

// Возвращает OHLCV и turnover по возрастанию timestamp.
func (c *BybitClient) GetKline(category, symbol, interval string, start, end int64, quiete bool) ([]m.KlineData, error) {
	if start > end {
		return nil, fmt.Errorf("parsing: start > end, try again later")
	}
	step := IntervalMs(interval)
	if step == 0 {
		return nil, fmt.Errorf("parsing: bad interval %q", interval)
	}
	if !quiete {
		defer fmt.Println()
	}

	mins := (end-start)/step + 1
	pages := (mins-1)/1000 + 1
	out := make([]m.KlineData, 0, mins)
	var page [1000]m.KlineData
	for i := int64(0); i < pages; i++ {
		s := start + i*1000*step
		e := min(s+999*step, end)
		resp, err := c.GetKlineR(category, symbol, interval, s, e)
		if !quiete {
			fmt.Printf("\r%-13v\t запрос %v/%v", strings.TrimSuffix(symbol, "USDT"), i+1, pages)
		}
		if err != nil {
			return nil, fmt.Errorf("%s page %d: %w", symbol, i+1, err)
		}
		var present [1000]bool
		for _, val := range resp.Result.List {
			bar, err := ll.ParseKlineSlice(val)
			if err != nil {
				return nil, fmt.Errorf("%s: %w", symbol, err)
			}
			if bar.Time < s || bar.Time > e || (bar.Time-start)%step != 0 {
				continue
			}
			pos := (bar.Time - s) / step
			if present[pos] {
				first := page[pos]
				if bar.Open != first.Open || bar.High != first.High || bar.Low != first.Low ||
					bar.Close != first.Close || bar.Volume != first.Volume || bar.Turnover != first.Turnover {
					return nil, fmt.Errorf("%s: conflicting duplicate candle at %d", symbol, bar.Time)
				}
				continue
			}
			page[pos] = bar
			present[pos] = true
		}
		for pos, ok := range present[:(e-s)/step+1] {
			if !ok {
				continue
			}
			b := page[pos]
			if !ll.ValidBar(b) {
				return nil, fmt.Errorf("%s: invalid OHLCVT at %d", symbol, b.Time)
			}
			if n := len(out); n > 0 && b.Time != out[n-1].Time+step {
				return nil, fmt.Errorf("%s: missing exchange candle at %d", symbol, out[n-1].Time+step)
			}
			out = append(out, b)
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("%s: %w в [%d..%d]", symbol, errNoCandles, start, end)
	}
	return out, nil
}

// Возвращает выдающиеся монеты (ri - сид, итог ~1.5-2x от него)
func (c *BybitClient) GetHypeCoins(ri int) ([]m.CoinDataTrim, error) {
	// Проверяем число запрашиваемых контрактов.
	if ri <= 0 {
		return nil, fmt.Errorf("hype: ri must be > 0")
	}

	// Получаем исключения
	excepts := make([]string, 0)
	if file, err := os.Open("symbols/.exceptions.txt"); err == nil {
		scanner := bufio.NewScanner(file)
		for scanner.Scan() {
			if s := strings.TrimSpace(scanner.Text()); s != "" {
				excepts = append(excepts, s+"USDT")
			}
		}
		file.Close()
		if err := scanner.Err(); err != nil {
			return nil, err
		}
	}

	// Получаем информацию монет и парсим её в одноразовую структуру
	tickers, err := c.GetTickersR("")
	if err != nil {
		return nil, err
	}
	type TempData struct {
		symbol           string
		vol, grow, tover float64
	}
	coinInfo := make([]TempData, 0, len(tickers.Result.List))
	for _, val := range tickers.Result.List {
		if slices.Contains(excepts, val.Symbol) || !strings.HasSuffix(val.Symbol, "USDT") {
			continue
		}
		v, _ := strconv.ParseFloat(val.Volume24h, 64)
		g, _ := strconv.ParseFloat(val.Price24hPcnt, 64)
		t, _ := strconv.ParseFloat(val.Turnover24h, 64)
		if t <= 0 {
			continue
		}
		coinInfo = append(coinInfo, TempData{val.Symbol, v, g, t})
	}
	if len(coinInfo) == 0 {
		return nil, fmt.Errorf("hype: пустой тикер")
	}
	ri = min(ri, len(coinInfo)) // отрицательного среза больше не будет

	result := make([]m.CoinDataTrim, 0, 4*ri)
	check := make(map[string]struct{}, 4*ri)
	add := func(t TempData) {
		if _, ok := check[t.symbol]; ok {
			return
		}
		check[t.symbol] = struct{}{}
		result = append(result, m.CoinDataTrim{
			Name: t.symbol, Volume24h: t.vol, Growth24h: t.grow, Turnover24h: t.tover,
		})
	}

	// Ключи считаем один раз
	keys := map[string]func(TempData) float64{
		"tover": func(t TempData) float64 { return t.tover },
		"grow":  func(t TempData) float64 { return t.grow },
		"drop":  func(t TempData) float64 { return -t.grow },
		"comb":  func(t TempData) float64 { return math.Abs(t.grow) * t.tover },
	}
	// Порядок фиксирован, чтобы результат был воспроизводим
	for _, k := range []string{"tover", "grow", "drop", "comb"} {
		key := keys[k]
		sort.Slice(coinInfo, func(i, j int) bool { return key(coinInfo[i]) > key(coinInfo[j]) })
		for _, val := range coinInfo[:ri] {
			add(val)
		}
	}
	return result, nil
}

// Выдаёт достаточные данные об определённой монете
func (c *BybitClient) GetCoinInfo(symbol string) (*m.CoinData, error) {
	statInfo, err := c.GetCoinInfoR(symbol)
	if err != nil {
		return nil, err
	}
	dynInfo, err := c.GetTickersR(symbol)
	if err != nil {
		return nil, err
	}

	if len(statInfo.Result.List) == 0 || len(dynInfo.Result.List) == 0 {
		return nil, fmt.Errorf("no data for %s", symbol)
	}

	price, _ := strconv.ParseFloat(dynInfo.Result.List[0].LastPrice, 64)
	hprice, _ := strconv.ParseFloat(dynInfo.Result.List[0].HighPrice24h, 64)
	lprice, _ := strconv.ParseFloat(dynInfo.Result.List[0].LowPrice24h, 64)
	t, _ := strconv.ParseFloat(dynInfo.Result.List[0].Turnover24h, 64)
	v, _ := strconv.ParseFloat(dynInfo.Result.List[0].Volume24h, 64)
	g, _ := strconv.ParseFloat(dynInfo.Result.List[0].Price24hPcnt, 64)
	fc, _ := strconv.ParseFloat(dynInfo.Result.List[0].FundingCap, 64)
	fr, _ := strconv.ParseFloat(dynInfo.Result.List[0].FundingRate, 64)
	nft, _ := strconv.ParseInt(dynInfo.Result.List[0].NextFundingTime, 10, 64)
	fi, _ := strconv.ParseInt(dynInfo.Result.List[0].FundingIntervalHour, 10, 64)
	oi, _ := strconv.ParseFloat(dynInfo.Result.List[0].OpenInterest, 64)
	oiu, _ := strconv.ParseFloat(dynInfo.Result.List[0].OpenInterestValue, 64)
	ap, _ := strconv.ParseFloat(dynInfo.Result.List[0].Ask1Price, 64)
	bp, _ := strconv.ParseFloat(dynInfo.Result.List[0].Bid1Price, 64)
	launch, _ := strconv.ParseInt(statInfo.Result.List[0].LaunchTime, 10, 64)
	delivery, _ := strconv.ParseInt(statInfo.Result.List[0].DeliveryTime, 10, 64)

	result := m.CoinData{
		Name:   symbol,
		Status: statInfo.Result.List[0].Status,

		Price:        price,
		HighPrice24h: hprice,
		LowPrice24h:  lprice,

		Turnover24h: t,
		Volume24h:   v,
		Growth24h:   g,

		FundingRate:     fr,
		FundingCap:      fc,
		NextFundingTime: nft,
		FundingInterval: fi * 60, // в минутах

		OpenInterest:    oi,
		OpenInterestUsd: oiu,

		AskPrice: ap,
		BidPrice: bp,

		LaunchTime:   launch,
		DeliveryTime: delivery,
		Time:         (statInfo.Time + dynInfo.Time) / 2,
	}

	return &result, nil
}
