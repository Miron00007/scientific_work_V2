package client

import (
	"errors"
	"fmt"
	"runtime"
	"slices"
	"strings"
	"sync"
	"time"
)

// Задаёт глубину истории и параллелизм загрузки.
type PrepareOpts struct {
	Years   int // календарные годы до последней закрытой минуты
	Workers int // 0: автоматически с учётом длины истории
	DoFix   bool
}

// Возвращает исходные параметры обновления.
func DefaultPrepareOpts() PrepareOpts {
	return PrepareOpts{Years: 1, DoFix: true}
}

// PrepareData загружает и проверяет минутную историю каждой монеты.
func (c *BybitClient) PrepareData(opts PrepareOpts) error {
	t0 := time.Now()
	req0 := c.restRequests.Load()
	if opts.Years < 1 || opts.Years > 50 || opts.Workers < 0 {
		return errors.New("years: 1..50, workers: 0 (авто) или положительное число")
	}

	// 1. Период загрузки и список инструментов.
	cutoff, end := historyBounds(t0, opts.Years)
	symbols, err := readSymbols()
	if err != nil {
		return err
	}
	if !slices.Contains(symbols, "BTCUSDT") {
		symbols = append([]string{"BTCUSDT"}, symbols...)
	}
	workers := opts.Workers
	if workers == 0 {
		// При заполнении OI, PI и L/S одна горутина держит историю одной монеты.
		workers = min(runtime.GOMAXPROCS(0), max(1, 8/opts.Years))
	}
	workers = min(workers, len(symbols))
	fmt.Println("=== Подготовка истории Bybit ===")
	fmt.Printf("OHLCVT → сетка → OI/PI/LSP · %s — %s UTC · монет %d · воркеров %d\n",
		time.UnixMilli(cutoff).UTC().Format(time.DateOnly), time.UnixMilli(end).UTC().Format(time.DateTime),
		len(symbols), workers)

	// 2. Загрузка и проверка истории по монетам.
	results := make(map[string]fileResult, len(symbols))
	var mu sync.Mutex
	runErr := runTasks(symbols, workers, func(symbol string, stage func(string)) error {
		var result fileResult
		err := withHistoryLock(symbol, func() error {
			stage("OHLCVT")
			downloadErr := c.syncSymbol(symbol, cutoff, end)
			var prepareErr error
			result, prepareErr = c.prepareSymbol(symbol, opts, stage)
			return errors.Join(downloadErr, prepareErr)
		})
		mu.Lock()
		results[symbol] = result
		mu.Unlock()
		return err
	})

	// 3. Сводка качества в порядке списка монет.
	total, saved := printHistoryQuality(symbols, results)
	fmt.Printf("\nВсего баров: %d · переписано файлов: %d · REST-запросов: %d · заняло %s\n",
		total, saved, c.restRequests.Load()-req0, time.Since(t0).Round(time.Second))
	return runErr
}

// Хранит результат обработки одного файла.
type fileResult struct {
	quality     ValidationResult
	bars        int
	read, saved bool
}

// Обновляет и проверяет историю одного инструмента.
func (c *BybitClient) prepareSymbol(symbol string, opts PrepareOpts, stage func(string)) (fileResult, error) {
	stage("чтение")
	var layout historyLayout
	bars, malformed, err := scanKlines(symbol, &layout)
	if err != nil {
		return fileResult{}, err
	}
	if len(bars) == 0 {
		return fileResult{}, fmt.Errorf("%s: пустой файл", symbol)
	}
	stored := fileResult{quality: ValidateKlines(bars, PIStep), bars: len(bars), read: true}
	firstChanged := len(bars)
	if opts.DoFix && malformed > 0 {
		firstChanged = 0
	}
	if opts.DoFix && !stored.quality.Clean() {
		stage("сетка")
		bars, err = c.repairGrid(symbol, bars)
		if err != nil {
			return stored, err
		}
		firstChanged = 0
	}
	stage("REST")
	ex, restErr := c.GetMissingExtras(symbol, bars)
	firstChanged = min(firstChanged, applyExtras(bars, PIStep, ex, true))
	if firstChanged < len(bars) {
		stage("запись")
		var prefix int64
		if firstChanged > 0 {
			prefix = layout.offsets[firstChanged]
		}
		if err := c.saveHistory(symPath(symbol), &layout, prefix, bars[firstChanged:]); err != nil {
			return stored, errors.Join(restErr, err)
		}
		stored = fileResult{quality: ValidateKlines(bars, PIStep), bars: len(bars), read: true, saved: true}
	}
	return stored, restErr
}

// Печатает качество данных и считает бары и обновлённые файлы.
func printHistoryQuality(symbols []string, results map[string]fileResult) (total, saved int) {
	fmt.Println("=== Качество истории ===")
	fmt.Printf("%-13v %9v %6v %6v %7v %7v %7v\n",
		"SYM", "BARS", "GAPS", "BAD", "NO_OI", "NO_PI", "NO_LSP")
	for _, symbol := range symbols {
		file := results[symbol]
		if !file.read {
			fmt.Printf("%-13s ERR\n", symbol)
			continue
		}
		r := file.quality
		total += file.bars
		if file.saved {
			saved++
		}
		fmt.Printf("%-13v %9d %6d %6d %7d %7d %7d\n",
			strings.TrimSuffix(symbol, "USDT"), file.bars, r.Gaps, r.BadOHLC, r.NoOI, r.NoPI, r.NoLSP)
	}
	return total, saved
}
