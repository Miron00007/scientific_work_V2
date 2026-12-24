package client

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"sort"
	"strconv"
	"sync"

	m "CRYPTO_TRADING_V2/models"
)

const (
	OIStep = 5 * 60_000 // родная сетка open-interest, мельче биржа не даёт
	LSStep = 5 * 60_000 // родная сетка account-ratio
	PIStep = 60_000     // premium index умеет 1min
)

// Хранит ряды интереса, соотношения позиций и премии.
type Extras struct{ OI, LSP, PI []m.Point }

// Сортирует наблюдения по времени.
func sortPoints(p []m.Point) {
	sort.Slice(p, func(i, j int) bool { return p[i].Time < p[j].Time })
}

// Отсекает бесконечности и неопределённые значения.
func finite(value float64) bool {
	return !math.IsNaN(value) && !math.IsInf(value, 0)
}

// Возвращает OI в монетах на сетке 5min (курсорная пагинация, ответ от нового к старому)
func (c *BybitClient) GetOpenInterest(symbol string, start, end int64) ([]m.Point, error) {
	out := make([]m.Point, 0, (end-start)/OIStep+1)
	cursor := ""
	visited := make(map[string]bool)
	for page := 0; page < 10000; page++ {
		resp, err := c.GetOpenInterestR(symbol, "5min", start, end, cursor)
		if err != nil {
			sortPoints(out)
			return out, err
		}
		for _, v := range resp.Result.List {
			ts, e1 := strconv.ParseInt(v.Timestamp, 10, 64)
			oi, e2 := strconv.ParseFloat(v.OpenInterest, 64)
			if e1 != nil || e2 != nil || !finite(oi) || oi < 0 || ts < start || ts > end {
				continue
			}
			out = append(out, m.Point{Time: ts, Val: oi})
		}
		cursor = resp.Result.NextPageCursor
		if cursor == "" || len(resp.Result.List) == 0 {
			sortPoints(out)
			return out, nil
		}
		if visited[cursor] {
			sortPoints(out)
			return out, fmt.Errorf("%s: repeated pagination cursor", symbol)
		}
		visited[cursor] = true
	}
	sortPoints(out)
	return out, fmt.Errorf("%s: pagination limit reached", symbol)
}

// Возвращает L/S по числу ДЕРЖАТЕЛЕЙ (buyRatio/sellRatio), сетка 5min
func (c *BybitClient) GetAccountRatio(symbol string, start, end int64) ([]m.Point, error) {
	out := make([]m.Point, 0, (end-start)/LSStep+1)
	cursor := ""
	visited := make(map[string]bool)
	for page := 0; page < 10000; page++ {
		resp, err := c.GetAccountRatioR(symbol, "5min", start, end, cursor)
		if err != nil {
			sortPoints(out)
			return out, err
		}
		for _, v := range resp.Result.List {
			ts, e0 := strconv.ParseInt(v.Timestamp, 10, 64)
			b, e1 := strconv.ParseFloat(v.BuyRatio, 64)
			s, e2 := strconv.ParseFloat(v.SellRatio, 64)
			if e0 != nil || e1 != nil || e2 != nil || !finite(b) || !finite(s) || b < 0 || s <= 0 || ts < start || ts > end {
				continue
			}
			if ratio := b / s; finite(ratio) {
				out = append(out, m.Point{Time: ts, Val: ratio})
			}
		}
		cursor = resp.Result.NextPageCursor
		if cursor == "" || len(resp.Result.List) == 0 {
			sortPoints(out)
			return out, nil
		}
		if visited[cursor] {
			sortPoints(out)
			return out, fmt.Errorf("%s: repeated pagination cursor", symbol)
		}
		visited[cursor] = true
	}
	sortPoints(out)
	return out, fmt.Errorf("%s: pagination limit reached", symbol)
}

// Возвращает Premium Index (это СТАВКА, не цена) на сетке 1min.
// Пагинация окнами по времени, как у kline - курсора тут нет
func (c *BybitClient) GetPremiumIndex(symbol string, start, end int64) ([]m.Point, error) {
	if offset := start % PIStep; offset > 0 {
		start += PIStep - offset
	}
	if start > end {
		return nil, nil
	}
	mins := (end-start)/PIStep + 1
	pages := (mins-1)/1000 + 1
	out := make([]m.Point, 0, mins)
	var values [1000]float64
	for i := pages - 1; i >= 0; i-- {
		s := start + i*1000*PIStep
		e := min(s+999*PIStep, end)
		resp, err := c.GetPremiumIndexR(symbol, "1", s, e)
		if err != nil {
			slices.Reverse(out)
			return out, err
		}
		var present [1000]bool
		for _, v := range resp.Result.List {
			if len(v) < 5 {
				continue
			}
			ts, e1 := strconv.ParseInt(v[0], 10, 64)
			cl, e2 := strconv.ParseFloat(v[4], 64) // close ставки
			if e1 != nil || e2 != nil || !finite(cl) || ts < s || ts > e || (ts-s)%PIStep != 0 {
				continue
			}
			pos := (ts - s) / PIStep
			values[pos] = cl
			present[pos] = true
		}
		for pos := (e - s) / PIStep; pos >= 0; pos-- {
			if present[pos] {
				out = append(out, m.Point{Time: s + pos*PIStep, Val: values[pos]})
			}
		}
	}
	slices.Reverse(out)
	return out, nil
}

// Backward as-of: значение считается известным не раньше, чем p.Time + lag.
// Берём последнее реально опубликованное, а не «примерно между соседями»
func asof(points []m.Point, at, lag int64) float64 {
	lo, hi := 0, len(points)
	for lo < hi {
		mid := (lo + hi) / 2
		if points[mid].Time+lag <= at {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	if lo == 0 || at-(points[lo-1].Time+lag) >= lag {
		return math.NaN()
	}
	return points[lo-1].Val
}

// Навешивает довесок на сетку свечей.
// OI/LSP - as-of с лагом в свой интервал (консервативно, зато без утечки).
// PI - минута в минуту: их бар закрывается ровно в момент closeAt
func AttachExtras(klines []m.KlineData, step int64, ex Extras) {
	applyExtras(klines, step, ex, false)
}

// Ответы с пропусками не меняют бары за пределами полученных интервалов.
func applyExtras(klines []m.KlineData, step int64, ex Extras, missingOnly bool) int {
	if len(ex.OI)+len(ex.LSP)+len(ex.PI) == 0 {
		return len(klines)
	}
	index := func(points []m.Point) map[int64]float64 {
		values := make(map[int64]float64, len(points))
		for _, p := range points {
			values[p.Time] = p.Val
		}
		return values
	}
	pi := index(ex.PI)
	first := len(klines)
	set := func(row int, dst *float64, value float64) {
		if finite(value) && *dst != value && (!missingOnly || math.IsNaN(*dst)) {
			*dst = value
			first = min(first, row)
		}
	}
	for i := range klines {
		k := &klines[i]
		if len(ex.OI) > 0 && (!missingOnly || math.IsNaN(k.OI)) {
			set(i, &k.OI, asof(ex.OI, k.Time+step, OIStep))
		}
		if len(ex.LSP) > 0 && (!missingOnly || math.IsNaN(k.LSP)) {
			set(i, &k.LSP, asof(ex.LSP, k.Time+step, LSStep))
		}
		if v, ok := pi[k.Time]; ok {
			set(i, &k.PI, v)
		}

	}
	return first
}

// Задаёт границы пропуска наблюдений.
type span struct{ start, end int64 }

// Объединяем соседние пропуски, если интервал между ними помещается в одну страницу API.
// Метка OI и L/S должна быть позже close−2*lag и не позже close−lag.
func missingSpans(bars []m.KlineData, value func(m.KlineData) float64, lag, nativeStep, pageSize int64) []span {
	var out []span
	for _, b := range bars {
		if !math.IsNaN(value(b)) {
			continue
		}
		lo, hi := b.Time, b.Time
		if lag > 0 {
			hi = b.Time + PIStep - lag
			lo = max(int64(0), hi-lag+1)
			if hi < lo {
				continue
			}
		}
		if n := len(out); n > 0 {
			prev := &out[n-1]
			if lo <= prev.end+nativeStep || hi-prev.start < pageSize*nativeStep {
				prev.end = max(prev.end, hi)
				continue
			}
		}
		out = append(out, span{lo, hi})
	}
	return out
}

// Запрашивает пропущенные участки дополнительных рядов.
func (c *BybitClient) GetMissingExtras(symbol string, bars []m.KlineData) (Extras, error) {
	var ex Extras
	if !sort.SliceIsSorted(bars, func(i, j int) bool { return bars[i].Time < bars[j].Time }) {
		bars = append([]m.KlineData(nil), bars...)
		sort.Slice(bars, func(i, j int) bool { return bars[i].Time < bars[j].Time })
	}
	type source struct {
		name             string
		lag, step, limit int64
		value            func(m.KlineData) float64
		get              func(string, int64, int64) ([]m.Point, error)
		points           *[]m.Point
	}
	sources := []source{
		{"OI", OIStep, OIStep, 200, func(b m.KlineData) float64 { return b.OI }, c.GetOpenInterest, &ex.OI},
		{"LSP", LSStep, LSStep, 500, func(b m.KlineData) float64 { return b.LSP }, c.GetAccountRatio, &ex.LSP},
		{"PI", 0, PIStep, 1000, func(b m.KlineData) float64 { return b.PI }, c.GetPremiumIndex, &ex.PI},
	}
	errs := make([]error, len(sources))
	var wg sync.WaitGroup
	for i, src := range sources {
		spans := missingSpans(bars, src.value, src.lag, src.step, src.limit)
		if len(spans) == 0 {
			continue
		}
		wg.Go(func() {
			var points []m.Point
			// Постоянный пропуск в истории не должен мешать обновлению за текущий день.
			for j := len(spans) - 1; j >= 0; j-- {
				window := spans[j]
				page, err := src.get(symbol, window.start, window.end)
				points = append(points, page...)
				if err != nil {
					errs[i] = fmt.Errorf("%s %d..%d: %w", src.name, window.start, window.end, err)
					break
				}
			}
			if len(spans) > 1 {
				sortPoints(points)
			}
			*src.points = points
		})
	}
	wg.Wait()
	return ex, errors.Join(errs...)
}
