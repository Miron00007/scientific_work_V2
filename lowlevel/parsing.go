/*
	Парсер строк/срезов OHLCVT + OI/PI/LS.

Формат строки (17 полей):
DATE TIME O H L C V: vol T: tover OI: oi PI: pi L/SRatio P: lsp
NaN = данных нет. Ноль - это ноль, а не пропуск.
*/
package lowlevel

import (
	"fmt"
	"math"
	"strconv"
	"strings"
	"time"

	m "CRYPTO_TRADING_V2/models"
)

// MSK - только для текстового рендера. Внутри проекта везде Unix ms (UTC).
// FixedZone, а не LoadLocation - чтобы не падать в контейнере без tzdata
var MSK = time.FixedZone("MSK", 3*60*60)

const klineFields = 17

// Единая точка форматирования - чтобы формат не расползся по проекту
func FormatKline(k m.KlineData) string {
	return string(AppendKline(nil, k))
}

// AppendKline записывает строку TXT в буфер, переданный вызывающей функцией.
func AppendKline(buf []byte, k m.KlineData) []byte {
	buf = time.UnixMilli(k.Time).In(MSK).AppendFormat(buf, "2006.01.02 15:04:05")
	field := func(prefix string, value float64, width int) {
		buf = append(buf, prefix...)
		start := len(buf)
		buf = strconv.AppendFloat(buf, value, 'g', -1, 64)
		for len(buf)-start < width {
			buf = append(buf, ' ')
		}
	}
	field("   ", k.Open, 9)
	field(" ", k.High, 9)
	field(" ", k.Low, 9)
	field(" ", k.Close, 9)
	field("\tV: ", k.Volume, 13)
	field("\tT: ", k.Turnover, 15)
	field("\tOI: ", k.OI, 16)
	field("\tPI: ", k.PI, 11)
	field("\tL/SRatio P: ", k.LSP, 9)
	return buf
}

// Пустой довесок для только что скачанной свечи
func WithNaNDressing(k m.KlineData) m.KlineData {
	nan := math.NaN()
	k.OI, k.PI, k.LSP = nan, nan, nan
	return k
}

// ParseKlineString разбирает свечу, OI, индекс премии и соотношение аккаунтов.
func ParseKlineString(line string, loc *time.Location) (m.KlineData, error) {
	var parts [klineFields]string
	n := 0
	for part := range strings.FieldsSeq(line) {
		if n == klineFields {
			return m.KlineData{}, fmt.Errorf("string parsing: expected %d fields", klineFields)
		}
		parts[n] = part
		n++
	}
	if n != klineFields {
		return m.KlineData{}, fmt.Errorf("string parsing: expected %d fields, got %d", klineFields, n)
	}
	if loc == nil {
		loc = MSK
	}
	if parts[6] != "V:" || parts[8] != "T:" {
		return m.KlineData{}, fmt.Errorf("string parsing: volume/turnover labels drifted")
	}
	if parts[10] != "OI:" || parts[12] != "PI:" || parts[14] != "L/SRatio" || parts[15] != "P:" {
		return m.KlineData{}, fmt.Errorf("string parsing: OI/PI/LSP labels drifted")
	}

	dateStr, timeStr := parts[0], parts[1]
	if len(dateStr) != 10 || len(timeStr) != 8 ||
		dateStr[4] != '.' || dateStr[7] != '.' || timeStr[2] != ':' || timeStr[5] != ':' {
		return m.KlineData{}, fmt.Errorf("string parsing: bad date/time shape %q %q", dateStr, timeStr)
	}

	var vals [9]float64
	for i, idx := range [...]int{2, 3, 4, 5, 7, 9, 11, 13, 16} {
		v, err := strconv.ParseFloat(parts[idx], 64)
		if err != nil {
			return m.KlineData{}, fmt.Errorf("parsing field %d: %w", idx, err)
		}
		vals[i] = v
	}

	ymd := [3]int{}
	hms := [3]int{}
	var err error
	if ymd[0], err = strconv.Atoi(dateStr[0:4]); err != nil {
		return m.KlineData{}, fmt.Errorf("parsing year: %w", err)
	}
	if ymd[1], err = strconv.Atoi(dateStr[5:7]); err != nil {
		return m.KlineData{}, fmt.Errorf("parsing month: %w", err)
	}
	if ymd[2], err = strconv.Atoi(dateStr[8:10]); err != nil {
		return m.KlineData{}, fmt.Errorf("parsing day: %w", err)
	}
	if hms[0], err = strconv.Atoi(timeStr[0:2]); err != nil {
		return m.KlineData{}, fmt.Errorf("parsing hour: %w", err)
	}
	if hms[1], err = strconv.Atoi(timeStr[3:5]); err != nil {
		return m.KlineData{}, fmt.Errorf("parsing minute: %w", err)
	}
	if hms[2], err = strconv.Atoi(timeStr[6:8]); err != nil {
		return m.KlineData{}, fmt.Errorf("parsing second: %w", err)
	}

	tm := time.Date(ymd[0], time.Month(ymd[1]), ymd[2], hms[0], hms[1], hms[2], 0, loc)
	if tm.Year() != ymd[0] || int(tm.Month()) != ymd[1] || tm.Day() != ymd[2] ||
		tm.Hour() != hms[0] || tm.Minute() != hms[1] || tm.Second() != hms[2] {
		return m.KlineData{}, fmt.Errorf("string parsing: invalid date/time %q %q", dateStr, timeStr)
	}
	return m.KlineData{
		Time: tm.UnixMilli(),
		Open: vals[0], High: vals[1], Low: vals[2], Close: vals[3],
		Volume: vals[4], Turnover: vals[5],
		OI: vals[6], PI: vals[7], LSP: vals[8],
	}, nil
}

// Разбирает list[i] из /v5/market/kline. Строгий - тихих нулей больше нет
func ParseKlineSlice(sp []string) (m.KlineData, error) {
	if len(sp) != 7 {
		return m.KlineData{}, fmt.Errorf("slice parsing: expected 7 fields, got %d", len(sp))
	}
	ts, err := strconv.ParseInt(sp[0], 10, 64)
	if err != nil {
		return m.KlineData{}, fmt.Errorf("parsing ts: %w", err)
	}
	var v [6]float64
	for i := 0; i < 6; i++ {
		if v[i], err = strconv.ParseFloat(sp[i+1], 64); err != nil {
			return m.KlineData{}, fmt.Errorf("parsing field %d: %w", i+1, err)
		}
	}
	return WithNaNDressing(m.KlineData{
		Time: ts, Open: v[0], High: v[1], Low: v[2], Close: v[3], Volume: v[4], Turnover: v[5],
	}), nil
}

// Быстрая проверка бара на физическую осмысленность
func ValidBar(k m.KlineData) bool {
	for _, v := range []float64{k.Open, k.High, k.Low, k.Close, k.Volume, k.Turnover} {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return false
		}
	}
	if k.Open <= 0 || k.High <= 0 || k.Low <= 0 || k.Close <= 0 {
		return false
	}
	if k.High < k.Low || k.High < math.Max(k.Open, k.Close) || k.Low > math.Min(k.Open, k.Close) {
		return false
	}
	if k.Volume < 0 || k.Turnover < 0 {
		return false
	}
	// VWAP обязан лежать внутри свечи - ловит рассинхрон полей
	if k.Volume > 0 {
		vwap := k.Turnover / k.Volume
		if vwap < k.Low*0.995 || vwap > k.High*1.005 {
			return false
		}
	}
	return true
}
