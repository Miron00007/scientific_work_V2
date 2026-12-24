package client

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	ll "CRYPTO_TRADING_V2/lowlevel"
	m "CRYPTO_TRADING_V2/models"
)

// Шаг сетки в миллисекундах по строковому интервалу Bybit
func IntervalMs(interval string) int64 {
	switch interval {
	case "D":
		return 86_400_000
	case "W":
		return 604_800_000
	}
	if v, err := strconv.Atoi(interval); err == nil && v > 0 {
		return int64(v) * 60_000
	}
	return 0
}

// BTC живёт в отдельной папке - он нужен всем остальным как рыночный контекст
func symPath(symbol string) string {
	if symbol == "BTCUSDT" {
		return "symbols/BTC/BTCUSDT.txt"
	}
	return "symbols/" + symbol + ".txt"
}

// Читает .symbols.txt и приводит к полноценным тикерам
func readSymbols() ([]string, error) {
	f, err := os.Open("symbols/.symbols.txt")
	if err != nil {
		return nil, err
	}
	defer f.Close()
	out := make([]string, 0, 128)
	seen := make(map[string]bool)
	scanner := bufio.NewScanner(f)
	for scanner.Scan() {
		s := strings.TrimSpace(scanner.Text())
		if s == "" {
			continue
		}
		if !strings.HasSuffix(s, "USDT") {
			s += "USDT"
		}
		if !seen[s] {
			out = append(out, s)
			seen[s] = true
		}
	}
	return out, scanner.Err()
}

// Запрашивает публичные данные рынка и возвращает заголовки лимитов.
func (c *BybitClient) plugRequest(endpoint string, params map[string]string) ([]byte, int, http.Header, error) {
	vals := url.Values{}
	for k, v := range params {
		if v != "" {
			vals.Set(k, v)
		}
	}
	req, err := http.NewRequest(http.MethodGet, c.baseURL+endpoint+"?"+vals.Encode(), nil)
	if err != nil {
		return nil, 0, nil, err
	}
	resp, err := c.httpClient.Do(req)
	if err != nil {
		return nil, 0, nil, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	return body, resp.StatusCode, resp.Header, err
}

// Дополняет недостающие свечи до текущего времени.
func (c *BybitClient) AddFileInfo() error {
	symbols, err := readSymbols()
	if err != nil {
		return err
	}
	if !slices.Contains(symbols, "BTCUSDT") {
		symbols = append([]string{"BTCUSDT"}, symbols...)
	}
	return runPool(symbols, 4, c.addOneSymbol)
}

// Определяет границы запрашиваемой истории.
func historyBounds(now time.Time, years int) (int64, int64) {
	end := now.UTC().Truncate(time.Minute).Add(-time.Minute)
	return end.AddDate(-years, 0, 0).UnixMilli(), end.UnixMilli()
}

// Дополняет файл одного инструмента.
func (c *BybitClient) addOneSymbol(symbol string) error {
	return withHistoryLock(symbol, func() error {
		start, end := historyBounds(time.Now(), DefaultPrepareOpts().Years)
		return c.syncSymbol(symbol, start, end)
	})
}

// Согласует локальную историю с доступными свечами.
func (c *BybitClient) syncSymbol(symbol string, cutoff, end int64) error {
	path := symPath(symbol)
	last, exists := lastValidKline(path)
	st, err := os.Stat(path)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if !exists && st != nil && st.Size() > 0 {
		return fmt.Errorf("%s: не удалось прочитать время последней свечи", path)
	}

	info, err := c.GetCoinInfoR(symbol)
	if err != nil {
		return fmt.Errorf("instruments-info: %w", err)
	}
	if len(info.Result.List) == 0 {
		return fmt.Errorf("%s: no instruments-info", symbol)
	}
	instrument := info.Result.List[0]
	start := cutoff
	if instrument.LaunchTime != "" || !exists {
		launch, err := strconv.ParseInt(instrument.LaunchTime, 10, 64)
		if err != nil {
			return fmt.Errorf("%s launch time: %w", symbol, err)
		}
		start = max(start, (launch+PIStep-1)/PIStep*PIStep)
	}
	if delivery, _ := strconv.ParseInt(instrument.DeliveryTime, 10, 64); delivery > 0 {
		end = min(end, delivery)
	}
	if exists {
		first, err := firstHistoryTime(path)
		if err != nil {
			return err
		}
		// Дозагрузка более ранних данных должна дойти до стыка. Иначе прежний файл сохраняется целиком.
		if instrument.LaunchTime != "" && start < first {
			if err := c.prependHistory(symbol, path, st, start, first-PIStep); err != nil {
				return err
			}
		}
		start = last.Time + PIStep
	}
	if start > end {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		return err
	}
	return c.fetchHistory(symbol, start, end, exists, func(bars []m.KlineData) error {
		return c.appendPage(path, bars)
	})
}

// Загружает страницы свечей и передаёт их обработчику.
func (c *BybitClient) fetchHistory(symbol string, start, end int64, contiguous bool, write func([]m.KlineData) error) error {
	for pageStart := start; pageStart <= end; {
		pageEnd := min(end, pageStart+999*PIStep)
		bars, err := c.GetKline("linear", symbol, "1", pageStart, pageEnd, true)
		if !contiguous && errors.Is(err, errNoCandles) && pageEnd < end {
			pageStart = pageEnd + PIStep
			continue
		}
		if err != nil {
			return err
		}
		if contiguous && bars[0].Time != pageStart {
			return fmt.Errorf("%s: expected next candle at %d, got %d", symbol, pageStart, bars[0].Time)
		}
		if err := write(bars); err != nil {
			return err
		}
		contiguous = true
		last := bars[len(bars)-1].Time
		if last+PIStep <= pageEnd {
			return fmt.Errorf("%s: incomplete page, last saved candle %d, requested through %d", symbol, last, pageEnd)
		}
		pageStart = last + PIStep
	}
	return nil
}

// Выдаёт топ n монет из tickers с указанным критерием.
func (c *BybitClient) GetTopNCond(tickers *m.DynCoinsResponse, exc []string, n int, cond string) ([]m.CoinDataTrim, error) {
	keyFn := map[string]func(m.CoinDataTrim) float64{
		"vol":      func(d m.CoinDataTrim) float64 { return d.Volume24h },
		"grow":     func(d m.CoinDataTrim) float64 { return d.Growth24h },
		"growDESC": func(d m.CoinDataTrim) float64 { return -d.Growth24h },
		"t-over":   func(d m.CoinDataTrim) float64 { return d.Turnover24h },
		"comb":     func(d m.CoinDataTrim) float64 { return math.Abs(d.Growth24h) * d.Turnover24h },
	}
	fn, ok := keyFn[cond]
	if !ok {
		return nil, fmt.Errorf("utils: \"cond\" is not correct")
	}

	type row struct {
		d   m.CoinDataTrim
		key float64
	}
	rows := make([]row, 0, len(tickers.Result.List))
	for _, val := range tickers.Result.List {
		if slices.Contains(exc, val.Symbol) {
			continue
		}
		t, _ := strconv.ParseFloat(val.Turnover24h, 64)
		v, _ := strconv.ParseFloat(val.Volume24h, 64)
		g, _ := strconv.ParseFloat(val.Price24hPcnt, 64)
		d := m.CoinDataTrim{Name: val.Symbol, Turnover24h: t, Volume24h: v, Growth24h: g}
		rows = append(rows, row{d, fn(d)})
	}
	sort.Slice(rows, func(i, j int) bool { return rows[i].key > rows[j].key })
	n = min(n, len(rows))
	result := make([]m.CoinDataTrim, 0, n)
	for _, r := range rows[:n] {
		result = append(result, r.d)
	}
	return result, nil
}

// Отчёт о качестве файла
type ValidationResult struct {
	Gaps      int // разрывы сетки по времени
	BadOHLC   int // физически невозможные бары
	Synthetic int // плоские затычки без сделок
	NoOI      int
	NoPI      int
	NoLSP     int
}

// Проверяет отсутствие нарушений в истории.
func (r ValidationResult) Clean() bool {
	return r.Gaps == 0 && r.BadOHLC == 0
}

// Проверяет сетку и довесок. Ловит то, что проверка "Open == 0" не видела никогда
func ValidateKlines(klines []m.KlineData, step int64) ValidationResult {
	var r ValidationResult
	for i, k := range klines {
		if !ll.ValidBar(k) {
			r.BadOHLC++
		}
		if k.Volume == 0 {
			r.Synthetic++
		}
		if step <= 0 || k.Time%step != 0 || (i > 0 && k.Time != klines[i-1].Time+step) {
			r.Gaps++
		}
		if math.IsNaN(k.OI) {
			r.NoOI++
		}
		if math.IsNaN(k.PI) {
			r.NoPI++
		}
		if math.IsNaN(k.LSP) {
			r.NoLSP++
		}
	}
	return r
}

// Чинит сетку по времени и дотягивает довесок.
func (c *BybitClient) FixFileKlines(sym string) error {
	symbol := sym
	if !strings.HasSuffix(symbol, "USDT") {
		symbol += "USDT"
	}
	return withHistoryLock(symbol, func() error {
		_, err := c.prepareSymbol(symbol, PrepareOpts{DoFix: true}, func(string) {})
		return err
	})
}

// Вызов нужен при нарушениях OHLC, порядка строк, дубликатах или пропущенных минутах.
func (c *BybitClient) repairGrid(symbol string, bars []m.KlineData) ([]m.KlineData, error) {
	const step = int64(PIStep)
	first, last := bars[0].Time, bars[0].Time
	good := make(map[int64]m.KlineData, len(bars))
	damaged := make(map[int64]m.KlineData)
	for _, k := range bars {
		if k.Time%step != 0 {
			return nil, fmt.Errorf("%s: off-grid timestamp %d", symbol, k.Time)
		}
		first = min(first, k.Time)
		last = max(last, k.Time)
		if ll.ValidBar(k) {
			good[k.Time] = k
		} else {
			damaged[k.Time] = k
		}
	}
	out := make([]m.KlineData, 0, len(bars))
	for at := first; at <= last; {
		if b, ok := good[at]; ok {
			out = append(out, b)
			at += step
			continue
		}
		start := at
		for at <= last {
			if _, ok := good[at]; ok {
				break
			}
			at += step
		}
		err := c.fetchHistory(symbol, start, at-step, true, func(missing []m.KlineData) error {
			for i := range missing {
				bar := &missing[i]
				if old, ok := damaged[bar.Time]; ok {
					// У этих наблюдений отдельный источник, и они относятся к той же минуте.
					bar.OI, bar.PI, bar.LSP = old.OI, old.PI, old.LSP
				}
			}
			out = append(out, missing...)
			return nil
		})
		if err != nil {
			return nil, fmt.Errorf("%s: repair %d..%d: %w", symbol, start, at-step, err)
		}
	}
	return out, nil
}

// Чинит истории монет из списка.
func (c *BybitClient) FixKlines() error {
	symbols, err := readSymbols()
	if err != nil {
		return err
	}
	if !slices.Contains(symbols, "BTCUSDT") {
		symbols = append([]string{"BTCUSDT"}, symbols...)
	}
	var errs []error
	for _, s := range symbols {
		if err := c.FixFileKlines(s); err != nil {
			log.Printf("[%s] %v", s, err)
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}
