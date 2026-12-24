package main

import (
	"flag"
	"log"
	"os"

	c "CRYPTO_TRADING_V2/client"
)

// Обновляет локальную историю рынка.
func main() {
	// 1. Параметры загрузки истории.
	opts := c.DefaultPrepareOpts()
	flag.IntVar(&opts.Years, "years", opts.Years, "сколько последних календарных лет запросить")
	flag.IntVar(&opts.Workers, "workers", opts.Workers, "число параллельных монет (0 — авто)")
	flag.Parse()

	// 2. Подготовка данных Bybit.
	client := c.NewBybitClient()
	defer client.Close()

	if err := client.PrepareData(opts); err != nil {
		log.Printf("подготовка завершилась с ошибками:\n%v", err)
		os.Exit(1)
	}
}
