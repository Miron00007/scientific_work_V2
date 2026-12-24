package client

import (
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"
	"sync"
	"time"
)

// Запускает обработку монет параллельно и возвращает общую ошибку.
func runPool(symbols []string, workers int, fn func(string) error) error {
	return runTasks(symbols, workers, func(symbol string, _ func(string)) error { return fn(symbol) })
}

// Распределяет инструменты между обработчиками и отслеживает этапы.
func runTasks(symbols []string, workers int, fn func(string, func(string)) error) error {
	if workers < 1 {
		workers = 1
	}
	ch := make(chan string)
	var mu sync.Mutex
	var errs []error
	start := time.Now()
	active := make(map[string]string)
	done := 0
	st, statErr := os.Stdout.Stat()
	terminal := statErr == nil && st.Mode()&os.ModeCharDevice != 0
	// Пул и таймер обновляют общую строку под одним мьютексом.
	status := func(detail string) {
		line := fmt.Sprintf("%d/%d · %s · %s", done, len(symbols), time.Since(start).Round(time.Second), detail)
		if terminal {
			fmt.Printf("\r%-72.72s", line)
		} else {
			fmt.Println(line)
		}
	}
	var wg sync.WaitGroup
	stop := make(chan struct{})
	var monitor sync.WaitGroup
	monitor.Add(1)
	go func() {
		defer monitor.Done()
		ticker := time.NewTicker(15 * time.Second)
		defer ticker.Stop()
		for {
			select {
			case <-stop:
				return
			case <-ticker.C:
				mu.Lock()
				names := make([]string, 0, len(active))
				for symbol, phase := range active {
					names = append(names, symbol+" "+phase)
				}
				slices.Sort(names)
				status(strings.Join(names, ", "))
				mu.Unlock()
			}
		}
	}()

	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for s := range ch {
				mu.Lock()
				active[s] = ""
				mu.Unlock()
				err := fn(s, func(phase string) {
					mu.Lock()
					active[s] = phase
					mu.Unlock()
				})
				mu.Lock()
				delete(active, s)
				done++
				if err != nil {
					errs = append(errs, fmt.Errorf("%s: %w", s, err))
					status(s + " · ошибка")
				} else if terminal {
					status(s + " · готово")
				}
				mu.Unlock()
			}
		}()
	}
	for _, s := range symbols {
		ch <- s
	}
	close(ch)
	wg.Wait()
	close(stop)
	monitor.Wait()
	if terminal {
		fmt.Print("\r", strings.Repeat(" ", 72), "\r")
	}
	fmt.Printf("  Обработано %d · успешно %d · ошибок %d · прошло %s\n",
		done, done-len(errs), len(errs), time.Since(start).Round(time.Second))
	return errors.Join(errs...)
}
