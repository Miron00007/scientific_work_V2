package client

import (
	ll "CRYPTO_TRADING_V2/lowlevel"
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	m "CRYPTO_TRADING_V2/models"
)

// Запрос только пропущенных премий.
func TestSparsePremiumRequests(t *testing.T) {
	var requests atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		fmt.Fprint(w, `{"retCode":0,"result":{"list":[]}}`)
	}))
	defer server.Close()
	c := NewBybitClient()
	defer c.Close()
	c.baseURL = server.URL
	bars := make([]m.KlineData, 30000)
	for i := range bars {
		bars[i].Time = int64(i+100) * PIStep
	}
	bars[0].PI = math.NaN()
	bars[len(bars)-1].PI = math.NaN()
	_, err := c.GetMissingExtras("TESTUSDT", bars)
	if err != nil || requests.Load() != 2 {
		t.Fatalf("requests=%d, want 2 for two gaps; err=%v", requests.Load(), err)
	}
}

// Сохранность корректного файла.
func TestCleanFileUntouched(t *testing.T) {
	t.Chdir(t.TempDir())
	c := NewBybitClient()
	defer c.Close()
	bars := []m.KlineData{{Time: 60000, Open: 1, High: 1, Low: 1, Close: 1}, {Time: 120000, Open: 1, High: 1, Low: 1, Close: 1}}
	if err := c.SafetySave("TESTUSDT", bars); err != nil {
		t.Fatal(err)
	}
	path := symPath("TESTUSDT")
	stamp := time.Unix(1234567890, 0)
	if err := os.Chtimes(path, stamp, stamp); err != nil {
		t.Fatal(err)
	}
	if err := c.FixFileKlines("TESTUSDT"); err != nil {
		t.Fatal(err)
	}
	st, err := os.Stat(filepath.Clean(path))
	if err != nil {
		t.Fatal(err)
	}
	if !st.ModTime().Equal(stamp) {
		t.Fatal("clean file was rewritten")
	}
}

// Скорость чтения и записи истории.
func BenchmarkHistoryIO(b *testing.B) {
	c := NewBybitClient()
	defer c.Close()
	bars := make([]m.KlineData, 20000)
	for i := range bars {
		bars[i] = m.KlineData{Time: 1700000000000 + int64(i)*60000, Open: 1.23, High: 2, Low: 1, Close: 1.5, OI: math.NaN()}
	}
	b.Chdir(b.TempDir())
	if err := c.SafetySave("TESTUSDT", bars); err != nil {
		b.Fatal(err)
	}
	b.Run("write", func(b *testing.B) {
		for b.Loop() {
			if err := c.WriteKlines(io.Discard, bars); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("read", func(b *testing.B) {
		for b.Loop() {
			if _, err := c.ReadKlines("TESTUSDT"); err != nil {
				b.Fatal(err)
			}
		}
	})
}

type httpFixture func(*http.Request) (*http.Response, error)

// Подменяет ответ транспорта.
func (f httpFixture) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

// Блокировка одновременной записи.
func TestPrepareRejectsConcurrentWriterForSameSymbol(t *testing.T) {
	t.Chdir(t.TempDir())
	first, second := NewBybitClient(), NewBybitClient()
	t.Cleanup(first.Close)
	t.Cleanup(second.Close)
	first.baseURL, second.baseURL = "https://bybit.invalid", "https://bybit.invalid"
	_, end := historyBounds(time.Now(), 1)
	seed := m.KlineData{Time: end - PIStep, Open: 1, High: 1, Low: 1, Close: 1}
	const symbol = "BTCUSDT"
	if err := first.SafetySave(symbol, []m.KlineData{seed}); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile("symbols/.symbols.txt", []byte(symbol+"\n"), 0600); err != nil {
		t.Fatal(err)
	}
	requested := make(chan struct{})
	release := make(chan struct{})
	finish := sync.OnceFunc(func() { close(release) })
	defer finish()
	fixture := func(onCandle func()) httpFixture {
		return func(r *http.Request) (*http.Response, error) {
			var payload string
			switch r.URL.Path {
			case "/v5/market/instruments-info":
				payload = fmt.Sprintf(`{"retCode":0,"result":{"list":[{"launchTime":"%d"}]}}`, seed.Time)
			case "/v5/market/kline":
				onCandle()
				start, _ := strconv.ParseInt(r.URL.Query().Get("start"), 10, 64)
				end, _ := strconv.ParseInt(r.URL.Query().Get("end"), 10, 64)
				var entries []string
				for at := start; at <= end; at += PIStep {
					entries = append(entries, fmt.Sprintf(`["%d","1","1","1","1","1","1"]`, at))
				}
				payload = `{"retCode":0,"result":{"list":[` + strings.Join(entries, ",") + `]}}`
			default:
				payload = `{"retCode":0,"result":{"list":[]}}`
			}
			return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(payload))}, nil
		}
	}
	first.httpClient.Transport = fixture(func() {
		close(requested)
		<-release
	})
	second.httpClient.Transport = fixture(func() {})
	opts := PrepareOpts{Years: 1, Workers: 1}
	finished := make(chan error, 1)
	go func() { finished <- first.PrepareData(opts) }()
	select {
	case <-requested:
	case err := <-finished:
		t.Fatalf("first writer finished before download: %v", err)
	case <-time.After(5 * time.Second):
		t.Fatal("first writer did not reach candle download")
	}
	secondErr := second.PrepareData(opts)
	finish()
	if err := <-finished; err != nil {
		t.Fatal(err)
	}
	if !errors.Is(secondErr, errHistoryBusy) || second.restRequests.Load() != 0 {
		t.Errorf("competing writer made %d REST requests and returned %v", second.restRequests.Load(), secondErr)
	}
	bars, err := first.ReadKlines(symbol)
	if err != nil || len(bars) < 2 || !ValidateKlines(bars, PIStep).Clean() {
		t.Fatalf("expected contiguous history after competing updates, got %v, %v", bars, err)
	}
}

// Освобождение блокировки после выхода.
func TestHistoryLockReleasedAfterProcessExit(t *testing.T) {
	const symbol = "TESTUSDT"
	const holdLock = "TRADING_V2_TEST_HOLD_HISTORY_LOCK"
	if os.Getenv(holdLock) == "1" {
		if err := withHistoryLock(symbol, func() error {
			fmt.Println("locked")
			_, err := io.Copy(io.Discard, os.Stdin)
			return err
		}); err != nil {
			t.Fatal(err)
		}
		return
	}
	t.Chdir(t.TempDir())
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, exe, "-test.run=^TestHistoryLockReleasedAfterProcessExit$")
	cmd.Env = append(os.Environ(), holdLock+"=1")
	stdin, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	defer stdin.Close()
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	var waitErr error
	wait := sync.OnceFunc(func() { waitErr = cmd.Wait() })
	defer func() {
		_ = cmd.Process.Kill()
		wait()
	}()
	line, err := bufio.NewReader(stdout).ReadString('\n')
	if err != nil || strings.TrimSpace(line) != "locked" {
		t.Fatalf("child did not acquire the symbol lock: %q, %v", line, err)
	}
	noop := func() error { return nil }
	if err := withHistoryLock(symbol, noop); !errors.Is(err, errHistoryBusy) {
		t.Fatalf("competing process could not see the lock: %v", err)
	}
	if err := withHistoryLock("OTHERUSDT", noop); err != nil {
		t.Fatalf("unrelated symbol is blocked: %v", err)
	}
	if err := cmd.Process.Kill(); err != nil {
		t.Fatal(err)
	}
	wait()
	if waitErr == nil {
		t.Fatal("expected the lock owner to have been terminated")
	}
	if err := withHistoryLock(symbol, noop); err != nil {
		t.Fatalf("lock remained held after process exit: %v", err)
	}
}

// Повторная подготовка без лишней перезаписи.
func TestPrepareTwiceRepairsWithoutRewritingCleanHistory(t *testing.T) {
	t.Chdir(t.TempDir())
	c := NewBybitClient()
	defer c.Close()
	// Бар 00:04 закрывается в 00:05. К этому моменту становится доступен OI за 00:00.
	day := time.Date(2024, 1, 1, 0, 0, 0, 0, time.UTC).UnixMilli()
	missing := day + 4*PIStep
	bar := m.KlineData{Time: missing - PIStep, Open: 1, High: 1, Low: 1, Close: 1, OI: 13, LSP: 7, PI: 0}
	next := bar
	next.Time += 2 * PIStep
	if err := c.SafetySave("BTCUSDT", []m.KlineData{bar, next}); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile("symbols/.symbols.txt", []byte("BTC\nBTCUSDT\n"), 0600); err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v5/market/instruments-info":
			fmt.Fprintf(w, `{"retCode":0,"result":{"list":[{"symbol":"BTCUSDT","deliveryTime":"%d"}]}}`, next.Time)
		case "/v5/market/kline":
			fmt.Fprintf(w, `{"retCode":0,"result":{"list":[["%d","1","1","1","1","1","1"]]}}`, missing)
		case "/v5/market/open-interest", "/v5/market/account-ratio":
			a, _ := strconv.ParseInt(r.URL.Query().Get("startTime"), 10, 64)
			b, _ := strconv.ParseInt(r.URL.Query().Get("endTime"), 10, 64)
			if day < a || day > b {
				t.Errorf("missing source timestamp: %d..%d", a, b)
			}
			fmt.Fprintf(w, `{"retCode":0,"result":{"list":[{"timestamp":"%d","openInterest":"5","buyRatio":"0.75","sellRatio":"0.25"}]}}`, day)
		case "/v5/market/premium-index-price-kline":
			fmt.Fprintf(w, `{"retCode":0,"result":{"list":[["%d","0","0","0","0"]]}}`, missing)
		default:
			t.Errorf("unexpected request %s", r.URL.Path)
			w.WriteHeader(400)
		}
	}))
	defer server.Close()
	c.baseURL = server.URL
	if err := c.PrepareData(DefaultPrepareOpts()); err != nil {
		t.Fatal(err)
	}
	out, err := c.ReadKlines("BTCUSDT")
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != 3 || out[1].OI != 5 || out[1].LSP != 3 || out[1].PI != 0 || out[0].OI != 13 {
		t.Fatal(out)
	}
	stamp := time.Unix(1234567890, 0)
	path := symPath("BTCUSDT")
	if err := os.Chtimes(path, stamp, stamp); err != nil {
		t.Fatal(err)
	}
	prev := c.restRequests.Load()
	if err := c.PrepareData(DefaultPrepareOpts()); err != nil {
		t.Fatal(err)
	}
	st, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if c.restRequests.Load()-prev != 1 || !st.ModTime().Equal(stamp) {
		t.Fatalf("REST=%d mtime=%s", c.restRequests.Load()-prev, st.ModTime())
	}
}

// Сохранность истории при неполном ответе.
func TestSparseResponsePreservesHistory(t *testing.T) {
	bars := []m.KlineData{{Time: 0, OI: 32, LSP: 3}, {Time: 240000, OI: math.NaN(), LSP: math.NaN()}, {Time: 540000, OI: math.NaN(), LSP: math.NaN()}}
	points := []m.Point{{Time: 0, Val: 0}}
	AttachExtras(bars, PIStep, Extras{OI: points, LSP: points})
	if bars[0].OI != 32 || bars[0].LSP != 3 || bars[1].OI != 0 || bars[1].LSP != 0 || !math.IsNaN(bars[2].OI) {
		t.Fatal(bars)
	}
}

// Формат минутной записи.
func TestKlineTXTFormat(t *testing.T) {
	b := m.KlineData{Time: 1700000000000, Open: 1e-9, High: 1e11, Low: 0.0001, Close: 0.1, Volume: 1.23456789, Turnover: 1048576, OI: math.NaN(), PI: math.Copysign(0, -1), LSP: 0.3}
	line := fmt.Sprintf("%s   %-9v %-9v %-9v %-9v\tV: %-13v\tT: %-15v\tOI: %-16v\tPI: %-11v\tL/SRatio P: %-9v", time.UnixMilli(b.Time).In(ll.MSK).Format("2006.01.02 15:04:05"), b.Open, b.High, b.Low, b.Close, b.Volume, b.Turnover, b.OI, b.PI, b.LSP)
	if got := ll.FormatKline(b); got != line {
		t.Fatalf("format differs\ngot %q\nwant %q", got, line)
	}
	got, err := ll.ParseKlineString(line, ll.MSK)
	if err != nil || got.Time != b.Time || got.LSP != b.LSP || !math.Signbit(got.PI) || !math.IsNaN(got.OI) {
		t.Fatalf("round trip: %+v %v", got, err)
	}
	for _, invalid := range []string{strings.Split(line, "\tOI:")[0], line + " V: 42"} {
		if _, err := ll.ParseKlineString(invalid, ll.MSK); err == nil {
			t.Fatalf("accepted noncanonical record %q", invalid)
		}
	}
}

// Расширение истории без замены существующих строк.
func TestSyncExpandsHistoryWithoutReplacingExistingRows(t *testing.T) {
	t.Chdir(t.TempDir())
	const first = int64(1700000040000)
	c := NewBybitClient()
	defer c.Close()
	symbol := "TESTUSDT"
	seed := m.KlineData{Time: first, Open: 1, High: 1, Low: 1, Close: 1, LSP: 7}
	if err := c.SafetySave(symbol, []m.KlineData{seed}); err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v5/market/instruments-info":
			fmt.Fprintf(w, `{"retCode":0,"result":{"list":[{"launchTime":"%d"}]}}`, first-60*PIStep)
		case "/v5/market/kline":
			start, _ := strconv.ParseInt(r.URL.Query().Get("start"), 10, 64)
			end, _ := strconv.ParseInt(r.URL.Query().Get("end"), 10, 64)
			if start != end || (start != first-PIStep && start != first+PIStep) {
				t.Errorf("unexpected request %d..%d", start, end)
			}
			fmt.Fprintf(w, `{"retCode":0,"result":{"list":[["%d","1","1","1","1","1","1"]]}}`, start)
		default:
			t.Errorf("unexpected endpoint %s", r.URL.Path)
		}
	}))
	defer server.Close()
	c.baseURL = server.URL
	if err := c.syncSymbol(symbol, first-PIStep, first+PIStep); err != nil {
		t.Fatal(err)
	}
	got, err := c.ReadKlines(symbol)
	if err != nil || len(got) != 3 || got[0].Time != first-PIStep || got[1].LSP != 7 || got[2].Time != first+PIStep {
		t.Fatal(got, err)
	}
}

// Продолжение с неудачной страницы.
func TestAppendResumesAtFailedPage(t *testing.T) {
	t.Chdir(t.TempDir())
	const last = int64(1700000040000)
	c := NewBybitClient()
	defer c.Close()
	seed := m.KlineData{Time: last, Open: 1, High: 1, Low: 1, Close: 1}
	if err := c.SafetySave("TESTUSDT", []m.KlineData{seed}); err != nil {
		t.Fatal(err)
	}
	var prefixRequests atomic.Int32
	var reject atomic.Bool
	reject.Store(true)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v5/market/instruments-info" {
			fmt.Fprintf(w, `{"retCode":0,"result":{"list":[{"deliveryTime":"%d"}]}}`, last+1001*PIStep)
			return
		}
		start, _ := strconv.ParseInt(r.URL.Query().Get("start"), 10, 64)
		end, _ := strconv.ParseInt(r.URL.Query().Get("end"), 10, 64)
		if start == last+PIStep {
			prefixRequests.Add(1)
		}
		if start == last+1001*PIStep && reject.Load() {
			http.Error(w, "fixture error", 400)
			return
		}
		fmt.Fprint(w, `{"retCode":0,"result":{"list":[`)
		for ts := end; ts >= start; ts -= PIStep {
			if ts != end {
				fmt.Fprint(w, ",")
			}
			fmt.Fprintf(w, `["%d","1","1","1","1","1","1"]`, ts)
		}
		fmt.Fprint(w, `]}}`)
	}))
	defer server.Close()
	c.baseURL = server.URL
	if err := c.addOneSymbol("TESTUSDT"); err == nil {
		t.Fatal("expected page failure")
	}
	if k, ok := lastValidKline(symPath("TESTUSDT")); !ok || k.Time != last+1000*PIStep {
		t.Fatalf("committed tail %d, want %d", k.Time, last+1000*PIStep)
	}
	reject.Store(false)
	if err := c.addOneSymbol("TESTUSDT"); err != nil {
		t.Fatal(err)
	}
	bars, err := c.ReadKlines("TESTUSDT")
	if err != nil || len(bars) != 1002 || !ValidateKlines(bars, PIStep).Clean() || prefixRequests.Load() != 1 {
		t.Fatalf("bars=%d first page requests=%d err=%v", len(bars), prefixRequests.Load(), err)
	}
}

// Сохранность начала файла.
func TestTailEnrichmentKeepsPrefixBytes(t *testing.T) {
	t.Chdir(t.TempDir())
	c := NewBybitClient()
	defer c.Close()
	a := m.KlineData{Time: 1700000040000, Open: 1, High: 1, Low: 1, Close: 1}
	b := a
	b.Time += PIStep
	b.PI = math.NaN()
	prefix := "  " + ll.FormatKline(a) + "\r\n\r\n"
	if err := os.MkdirAll("symbols", 0755); err != nil {
		t.Fatal(err)
	}
	path := symPath("TESTUSDT")
	if err := os.WriteFile(path, []byte(prefix+ll.FormatKline(b)+"\r\n"), 0600); err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintf(w, `{"retCode":0,"result":{"list":[["%d","0","0","0","0.25"]]}}`, b.Time)
	}))
	defer server.Close()
	c.baseURL = server.URL
	if err := c.FixFileKlines("TESTUSDT"); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	b.PI = 0.25
	if string(got) != prefix+ll.FormatKline(b)+"\n" {
		t.Fatal("tail enrichment reformatted unchanged bytes")
	}
}

// Получение последних данных при старой ошибке.
func TestRESTErrorOnOldGapStillFillsLatest(t *testing.T) {
	const first = int64(1700000040000)
	const last = first + 3000*PIStep
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Query().Get("start") == strconv.FormatInt(first, 10) {
			http.Error(w, "historical window unavailable", 400)
			return
		}
		fmt.Fprintf(w, `{"retCode":0,"result":{"list":[["%d","0","0","0","0"]]}}`, last)
	}))
	defer server.Close()
	c := NewBybitClient()
	defer c.Close()
	c.baseURL = server.URL
	bars := []m.KlineData{{Time: first, PI: math.NaN()}, {Time: last, PI: math.NaN()}}
	ex, err := c.GetMissingExtras("TESTUSDT", bars)
	if err == nil || len(ex.PI) != 1 || ex.PI[0].Time != last {
		t.Fatalf("fresh observations %v; error %v", ex.PI, err)
	}
}

// Отказ от устаревшего снимка.
func TestRejectStaleHistorySnapshot(t *testing.T) {
	t.Chdir(t.TempDir())
	c := NewBybitClient()
	defer c.Close()
	k := m.KlineData{Time: 1700000040000, Open: 1, High: 1, Low: 1, Close: 1}
	const sym = "TESTUSDT"
	if err := c.SafetySave(sym, []m.KlineData{k}); err != nil {
		t.Fatal(err)
	}
	var layout historyLayout
	bars, _, err := scanKlines(sym, &layout)
	if err != nil {
		t.Fatal(err)
	}
	k.Time += PIStep
	if err := c.appendPage(symPath(sym), []m.KlineData{k}); err != nil {
		t.Fatal(err)
	}
	if err := c.saveHistory(symPath(sym), &layout, 0, bars); err == nil {
		t.Fatal("stale save succeeded")
	}
	after, err := c.ReadKlines(sym)
	if err != nil || len(after) != 2 || after[1].Time != k.Time {
		t.Fatal(after, err)
	}
}

// Общий лимит запросов.
func TestIndependentRESTSourcesShareLimiter(t *testing.T) {
	var arrived atomic.Int32
	ready := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if arrived.Add(1) == 3 {
			close(ready)
		}
		select {
		case <-ready:
		case <-time.After(2 * time.Second):
			t.Error("independent requests serialized")
		}
		fmt.Fprint(w, `{"retCode":0,"result":{"list":[]}}`)
	}))
	defer server.Close()
	c := NewBybitClient()
	defer c.Close()
	c.baseURL = server.URL
	_, err := c.GetMissingExtras("TESTUSDT", []m.KlineData{{Time: 1700000040000, OI: math.NaN(), PI: math.NaN(), LSP: math.NaN()}})
	if err != nil || c.restRequests.Load() != 3 {
		t.Fatal(err, c.restRequests.Load())
	}
}

// Скорость атомарной замены хвоста.
func BenchmarkAtomicTailSave(b *testing.B) {
	b.Chdir(b.TempDir())
	c := NewBybitClient()
	defer c.Close()
	rows := make([]m.KlineData, 100000)
	for i := range rows {
		rows[i] = m.KlineData{Time: 1700000040000 + int64(i)*PIStep, Open: 1, High: 2, Low: 1, Close: 1.25, OI: 2375.2, PI: -0.00017985}
	}
	const sym = "TESTUSDT"
	if err := c.SafetySave(sym, rows); err != nil {
		b.Fatal(err)
	}
	var layout historyLayout
	if _, _, err := scanKlines(sym, &layout); err != nil {
		b.Fatal(err)
	}
	for _, bc := range []struct {
		name  string
		first int
	}{{"full", 0}, {"last_60", len(rows) - 60}} {
		b.Run(bc.name, func(b *testing.B) {
			for b.Loop() {
				var err error
				layout.file, err = os.Stat(symPath(sym))
				if err != nil {
					b.Fatal(err)
				}
				if err := c.saveHistory(symPath(sym), &layout, layout.offsets[bc.first], rows[bc.first:]); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// Дозагрузка до первой сделки.
func TestBackfillBeforeFirstTrade(t *testing.T) {
	t.Chdir(t.TempDir())
	launch := time.Now().UTC().Add(-48 * time.Hour).Truncate(time.Minute).UnixMilli()
	actual := launch + 1001*PIStep
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v5/market/instruments-info" {
			fmt.Fprintf(w, `{"retCode":0,"result":{"list":[{"launchTime":"%d","deliveryTime":"%d"}]}}`, launch, actual)
			return
		}
		end, _ := strconv.ParseInt(r.URL.Query().Get("end"), 10, 64)
		if end < actual {
			fmt.Fprint(w, `{"retCode":0,"result":{"list":[]}}`)
			return
		}
		fmt.Fprintf(w, `{"retCode":0,"result":{"list":[["%d","1","1","1","1","1","1"]]}}`, actual)
	}))
	defer server.Close()
	c := NewBybitClient()
	defer c.Close()
	c.baseURL = server.URL
	if err := c.addOneSymbol("TESTUSDT"); err != nil {
		t.Fatal(err)
	}
	bars, err := c.ReadKlines("TESTUSDT")
	if err != nil || len(bars) != 1 || bars[0].Time != actual {
		t.Fatal(bars, err)
	}
}

// Сохранность новой страницы при ошибке старой.
func TestPremiumKeepsLatestPageAfterOlderPageFails(t *testing.T) {
	const start = int64(1700000040000)
	end := start + 1001*PIStep
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Query().Get("start") == strconv.FormatInt(start, 10) {
			http.Error(w, "archive unavailable", 400)
			return
		}
		fmt.Fprintf(w, `{"retCode":0,"result":{"list":[["%d","0","0","0","0.5"],["%d","0","0","0","0"]]}}`, end, end-PIStep)
	}))
	defer server.Close()
	c := NewBybitClient()
	defer c.Close()
	c.baseURL = server.URL
	points, err := c.GetPremiumIndex("TESTUSDT", start, end)
	if err == nil || len(points) != 2 || points[0].Time != end-PIStep || points[1].Time != end {
		t.Fatal(points, err)
	}
}
