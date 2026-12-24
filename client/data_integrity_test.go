package client

import (
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"

	ll "CRYPTO_TRADING_V2/lowlevel"
	m "CRYPTO_TRADING_V2/models"
)

// Доступность и срок наблюдения.
func TestAsOfPublicationAndExpiry(t *testing.T) {
	points := []m.Point{{Time: 0, Val: 5}}
	if !math.IsNaN(asof(points, 299999, 300000)) || asof(points, 300000, 300000) != 5 ||
		!math.IsNaN(asof(points, 600000, 300000)) {
		t.Fatal("observation outside its availability interval")
	}
}

// Время биржи на короткой странице.
func TestShortKlinePageKeepsExchangeTimes(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"retCode":0,"result":{"list":[["120000","1","1","1","1","1","1"],["60000","1","1","1","1","1","1"]]}}`)
	}))
	defer server.Close()
	c := NewBybitClient()
	defer c.Close()
	c.baseURL = server.URL
	bars, err := c.GetKline("linear", "TESTUSDT", "1", 0, 180000, true)
	if err != nil || len(bars) != 2 || bars[0].Time != 60000 || bars[1].Time != 120000 {
		t.Fatalf("unexpected short page: %v, %v", bars, err)
	}
}

// Конфликтующие дубликаты свечей.
func TestKlineRejectsConflictingDuplicate(t *testing.T) {
	for _, tc := range []struct {
		name  string
		close string
		ok    bool
	}{{"identical", "1", true}, {"conflicting", "2", false}} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				fmt.Fprintf(w, `{"retCode":0,"result":{"list":[["60000","1","2","1","1","1","1"],["60000","1","2","1","%s","1","1"]]}}`, tc.close)
			}))
			defer server.Close()
			c := NewBybitClient()
			defer c.Close()
			c.baseURL = server.URL
			bars, err := c.GetKline("linear", "TESTUSDT", "1", PIStep, PIStep, true)
			if tc.ok && (err != nil || len(bars) != 1) {
				t.Fatalf("identical duplicate: bars %v, error %v", bars, err)
			}
			if !tc.ok && (err == nil || !strings.Contains(err.Error(), "duplicate") || len(bars) != 0) {
				t.Fatalf("conflicting duplicate: bars %v, error %v", bars, err)
			}
		})
	}
}

// Недопустимые значения дополнительных рядов.
func TestMissingExtrasRejectInvalidMarketValues(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v5/market/open-interest":
			fmt.Fprint(w, `{"retCode":0,"result":{"list":[{"timestamp":"300000","openInterest":"+Inf"}]}}`)
		case "/v5/market/account-ratio":
			fmt.Fprint(w, `{"retCode":0,"result":{"list":[{"timestamp":"300000","buyRatio":"-0.2","sellRatio":"0.4"}]}}`)
		case "/v5/market/premium-index-price-kline":
			fmt.Fprint(w, `{"retCode":0,"result":{"list":[["540000","0","0","0","+Inf"]]}}`)
		default:
			t.Errorf("unexpected endpoint %s", r.URL.Path)
		}
	}))
	defer server.Close()
	c := NewBybitClient()
	defer c.Close()
	c.baseURL = server.URL
	bars := []m.KlineData{ll.WithNaNDressing(m.KlineData{Time: 540000})}
	ex, err := c.GetMissingExtras("TESTUSDT", bars)
	if err != nil {
		t.Fatal(err)
	}
	if len(ex.OI)+len(ex.LSP)+len(ex.PI) != 0 {
		t.Fatalf("accepted invalid data: %+v", ex)
	}
}

// Отказ при смещении сетки.
func TestOffGridHistoryIsRejected(t *testing.T) {
	t.Chdir(t.TempDir())
	c := NewBybitClient()
	defer c.Close()
	bar := m.KlineData{Time: 90000, Open: 1, High: 1, Low: 1, Close: 1}
	next := bar
	next.Time += PIStep
	if err := c.SafetySave("TESTUSDT", []m.KlineData{bar, next}); err != nil {
		t.Fatal(err)
	}
	err := c.FixFileKlines("TESTUSDT")
	if err == nil || !strings.Contains(err.Error(), "off-grid timestamp") {
		t.Fatalf("wanted off-grid error, got %v", err)
	}
}

// Сохранность доли аккаунтов.
func TestHistoryEnrichmentPreservesAccountRatio(t *testing.T) {
	t.Chdir(t.TempDir())
	c := NewBybitClient()
	defer c.Close()
	bar := m.KlineData{Time: PIStep, Open: 1, High: 1, Low: 1, Close: 1, PI: math.NaN(), LSP: .75}
	path := symPath("TESTUSDT")
	if err := os.MkdirAll("symbols", 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(ll.FormatKline(bar)+"\n"), 0600); err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		fmt.Fprint(w, `{"retCode":0,"result":{"list":[["60000","0","0","0","0.25"]]}}`)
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
	row, err := ll.ParseKlineString(string(got), ll.MSK)
	if err != nil || row.LSP != bar.LSP || row.PI != .25 {
		t.Fatalf("wanted enriched candle with its account ratio, got %q, %v", got, err)
	}
}

// Независимые наблюдения при ремонте свечи.
func TestCandleRepairPreservesIndependentObservations(t *testing.T) {
	t.Chdir(t.TempDir())
	c := NewBybitClient()
	defer c.Close()
	bar := m.KlineData{Time: PIStep, Open: 0, High: 2, Low: 1, Close: 1, OI: 7, PI: -0.1, LSP: 3}
	if err := c.SafetySave("TESTUSDT", []m.KlineData{bar}); err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v5/market/kline" {
			t.Errorf("unexpected request to %s", r.URL.Path)
		}
		fmt.Fprint(w, `{"retCode":0,"result":{"list":[["60000","1","2","1","1","1","1"]]}}`)
	}))
	defer server.Close()
	c.baseURL = server.URL
	if err := c.FixFileKlines("TESTUSDT"); err != nil {
		t.Fatal(err)
	}
	rows, err := c.ReadKlines("TESTUSDT")
	if err != nil || len(rows) != 1 {
		t.Fatalf("read repaired history: %v, %v", rows, err)
	}
	got := rows[0]
	if got.Open != 1 || got.OI != bar.OI || got.PI != bar.PI || got.LSP != bar.LSP {
		t.Fatalf("expected corrected candle with existing observations, got %+v", got)
	}
}

// Завершение ожидания после закрытия клиента.
func TestClosedClientUnblocksRequestWithoutToken(t *testing.T) {
	c := NewBybitClient()
	c.Close()
	c.lim = &limiter{tokens: make(chan struct{}), stop: make(chan struct{})}
	defer close(c.lim.tokens)
	c.Close()
	c.httpClient.Transport = httpFixture(func(_ *http.Request) (*http.Response, error) {
		return nil, fmt.Errorf("request reached transport")
	})
	done := make(chan error, 1)
	go func() {
		_, err := c.GetTickersR("")
		done <- err
	}()
	select {
	case err := <-done:
		if err == nil || !strings.Contains(err.Error(), "client is closed") {
			t.Fatalf("wanted closed-client error, got %v", err)
		}
	case <-time.After(100 * time.Millisecond):
		t.Fatal("request is blocked after Close")
	}
}
