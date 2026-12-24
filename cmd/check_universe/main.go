package main

import (
	"fmt"
	"log"
	"strings"
	"time"

	"CRYPTO_TRADING_V2/client"
)

// Выводит текущую выборку инструментов.
func main() {
	c := client.NewBybitClient()
	defer c.Close()
	start := time.Now().UTC()
	coins, err := c.GetHypeCoins(15)
	if err != nil {
		log.Fatal(err)
	}
	names := make([]string, 0, len(coins))
	for _, coin := range coins {
		names = append(names, coin.Name)
	}
	fmt.Printf("Go GetHypeCoins(15), %s .. %s UTC, %d symbols: %s\n",
		start.Format(time.RFC3339), time.Now().UTC().Format(time.RFC3339),
		len(names), strings.Join(names, ", "))
}
