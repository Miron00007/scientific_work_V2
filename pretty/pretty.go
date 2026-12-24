/* Красивый и минималистичный вывод информации в консоль */
package pretty

import (
	"encoding/json"
	"fmt"
	"io"
	"time"

	c "CRYPTO_TRADING_V2/client"
	m "CRYPTO_TRADING_V2/models"
)

// Записывает минутные свечи за последний завершённый час.
func POHLCVT(c *c.BybitClient, w io.Writer, symbol string) error {
	now := time.Now().Truncate(time.Minute)
	start := now.Add(-1 * time.Hour).UnixMilli()
	end := now.Add(-1 * time.Minute).UnixMilli()
	kline, err := c.GetKline("linear", symbol, "1", int64(start), int64(end), false)
	if err != nil {
		return err
	}
	c.WriteKlines(w, kline)
	return nil
}

// Выводит топ n монет по определённому heading (V, G, Gd, T, C)
func PTOPn(c *c.BybitClient, n int, heading string) error {
	tickers, err := c.GetTickersR("")
	if err != nil {
		return err
	}
	if len(tickers.Result.List) == 0 {
		return fmt.Errorf("no more data: пустой тикер")
	}

	var cdata []m.CoinDataTrim
	switch heading {
	case "V":
		cdata, err = c.GetTopNCond(tickers, nil, n, "vol")
	case "G":
		cdata, err = c.GetTopNCond(tickers, nil, n, "grow")
	case "Gd":
		cdata, err = c.GetTopNCond(tickers, nil, n, "growDESC")
	case "T":
		cdata, err = c.GetTopNCond(tickers, nil, n, "t-over")
	case "C":
		cdata, err = c.GetTopNCond(tickers, nil, n, "comb")
	default:
		return fmt.Errorf("pretty: неизвестный heading %q", heading)
	}
	if err != nil {
		return err
	}

	for _, val := range cdata {
		fmt.Printf("%-15v\t %+4.3f%%\t%15.4f$\t%12.2f\n", val.Name[:len(val.Name)-4], val.Growth24h*100, val.Turnover24h, val.Volume24h)
	}
	return nil
}

// Выводит информацию о монете
func PCoinInfo(c *c.BybitClient, symbol string) error {
	data, err := c.GetCoinInfo(symbol)
	if err != nil {
		return err
	}
	jsonData, _ := json.MarshalIndent(data, "", "  ")
	fmt.Println(string(jsonData))
	return nil
}
