package client

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"strings"

	"github.com/gofrs/flock"

	ll "CRYPTO_TRADING_V2/lowlevel"
	m "CRYPTO_TRADING_V2/models"
)

var errHistoryBusy = errors.New("history is already being updated")

// Сериализует изменения истории одного инструмента.
func withHistoryLock(symbol string, update func() error) (err error) {
	lockDir := filepath.Join("symbols", ".locks")
	if err := os.MkdirAll(lockDir, 0755); err != nil {
		return err
	}
	// Служебный файл не удаляем: другой процесс может уже открывать тот же путь.
	lock := flock.New(filepath.Join(lockDir, filepath.Base(symPath(symbol))+".lock"))
	locked, err := lock.TryLock()
	if err != nil {
		return fmt.Errorf("lock history for %s: %w", symbol, err)
	}
	if !locked {
		return errHistoryBusy
	}
	defer func() { err = errors.Join(err, lock.Close()) }()
	return update()
}

// Выводит красиво и куда угодно список Kline (дополняет)
func (c *BybitClient) WriteKlines(w io.Writer, klines []m.KlineData) error {
	bw := bufio.NewWriterSize(w, min(1<<20, max(4096, len(klines)*192)))
	line := make([]byte, 0, 256)
	for _, v := range klines {
		line = append(ll.AppendKline(line[:0], v), '\n')
		if _, err := bw.Write(line); err != nil {
			return err
		}
	}
	return bw.Flush()
}

// Читает свечи указанного инструмента.
func (c *BybitClient) ReadKlines(symbol string) ([]m.KlineData, error) {
	bars, _, err := scanKlines(symbol, nil)
	return bars, err
}

// Смещения в байтах относятся к этой версии файла и позволяют дословно скопировать
// проверенное начало файла вместе с CRLF и пустыми строками.
type historyLayout struct {
	file    os.FileInfo
	offsets []int64
}

// Сверяет состояние файла перед обновлением.
func (l *historyLayout) check(path string) error {
	current, err := os.Stat(path)
	if err != nil {
		return err
	}
	if current.Size() != l.file.Size() || !current.ModTime().Equal(l.file.ModTime()) || !os.SameFile(current, l.file) {
		return fmt.Errorf("%s: history changed during update; retry", path)
	}
	return nil
}

// Читает свечи и определяет состояние файла.
func scanKlines(symbol string, layout *historyLayout) ([]m.KlineData, int, error) {
	symfile, err := os.Open(symPath(symbol))
	if err != nil {
		return nil, 0, err
	}
	defer symfile.Close()

	scanner := bufio.NewScanner(symfile)
	scanner.Buffer(make([]byte, 0, 64<<10), 1<<20)
	st, err := symfile.Stat()
	if err != nil {
		return nil, 0, err
	}
	data := make([]m.KlineData, 0, st.Size()/180+1)
	var lineStart int64
	if layout != nil {
		layout.file = st
		layout.offsets = make([]int64, 0, cap(data))
		var consumed int64
		scanner.Split(func(data []byte, eof bool) (int, []byte, error) {
			advance, token, err := bufio.ScanLines(data, eof)
			lineStart = consumed
			consumed += int64(advance)
			return advance, token, err
		})
	}
	bad := 0
	for scanner.Scan() {
		line := scanner.Text()
		if strings.TrimSpace(line) == "" {
			continue
		}
		kline, err := ll.ParseKlineString(line, ll.MSK)
		if err != nil {
			bad++
			continue
		}
		if layout != nil {
			layout.offsets = append(layout.offsets, lineStart)
		}
		data = append(data, kline)
	}
	if err := scanner.Err(); err != nil {
		return nil, 0, err
	}
	if bad > len(data)/100 {
		return nil, bad, fmt.Errorf("%s: %d битых строк из %d - файл под замену", symbol, bad, len(data)+bad)
	}
	if bad > 0 {
		log.Printf("[%s] пропущено битых строк: %d", symbol, bad)
	}
	return data, bad, nil
}

// Последняя валидная строка файла. Оборванный после краша хвост больше не валит процесс
func lastValidKline(path string) (m.KlineData, bool) {
	f, err := os.Open(path)
	if err != nil {
		return m.KlineData{}, false
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil || st.Size() == 0 {
		return m.KlineData{}, false
	}
	size := min(int64(16<<10), st.Size())
	buf := make([]byte, size)
	if _, err := f.ReadAt(buf, st.Size()-size); err != nil && err != io.EOF {
		return m.KlineData{}, false
	}
	lines := strings.Split(string(buf), "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		if strings.TrimSpace(lines[i]) == "" {
			continue
		}
		if k, err := ll.ParseKlineString(lines[i], ll.MSK); err == nil {
			return k, true
		}
	}
	return m.KlineData{}, false
}

// Находит начало сохранённой истории.
func firstHistoryTime(path string) (int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	s := bufio.NewScanner(f)
	for s.Scan() {
		if bar, err := ll.ParseKlineString(s.Text(), ll.MSK); err == nil {
			return bar.Time, nil
		}
	}
	return 0, errors.Join(fmt.Errorf("%s: no valid first candle", path), s.Err())
}

// Добавляет недостающие свечи в начало файла.
func (c *BybitClient) prependHistory(symbol, path string, old os.FileInfo, start, end int64) error {
	tmp, err := os.CreateTemp(filepath.Dir(path), ".prepend-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	defer tmp.Close()
	err = c.fetchHistory(symbol, start, end, false, func(bars []m.KlineData) error {
		return c.WriteKlines(tmp, bars)
	})
	if errors.Is(err, errNoCandles) {
		// Запуск контракта может предшествовать первой сделке. Пустое начало дополнять нечем.
		if pos, seekErr := tmp.Seek(0, io.SeekCurrent); seekErr == nil && pos == 0 {
			return nil
		}
	}
	if err != nil {
		return err
	}
	layout := historyLayout{file: old}
	if err := layout.check(path); err != nil {
		return err
	}
	src, err := os.Open(path)
	if err != nil {
		return err
	}
	_, copyErr := io.Copy(tmp, src)
	if err := errors.Join(copyErr, src.Close()); err != nil {
		return err
	}
	if err := errors.Join(tmp.Sync(), tmp.Close()); err != nil {
		return err
	}
	if err := layout.check(path); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), path)
}

// Дописывает очередную страницу свечей.
func (c *BybitClient) appendPage(path string, bars []m.KlineData) (err error) {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR|os.O_APPEND, 0666)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, f.Close()) }()
	st, err := f.Stat()
	if err != nil {
		return err
	}
	// В старом TXT последняя заполненная строка может не заканчиваться переводом строки.
	var last [1]byte
	if st.Size() > 0 {
		if _, err = f.ReadAt(last[:], st.Size()-1); err != nil {
			return err
		}
	}
	if st.Size() > 0 && last[0] != '\n' {
		_, err = f.Write([]byte{'\n'})
	}
	if err == nil {
		err = c.WriteKlines(f, bars)
	}
	if err == nil {
		err = f.Sync()
	}
	if err != nil {
		// В этом запуске данные каждого инструмента записывает один обработчик.
		return errors.Join(err, f.Truncate(st.Size()), f.Sync())
	}
	return nil
}

// Атомарно сохраняет klines у symbol (заменяет).
func (c *BybitClient) SafetySave(symbol string, klines []m.KlineData) error {
	return withHistoryLock(symbol, func() error {
		return c.saveHistory(symPath(symbol), nil, 0, klines)
	})
}

// Сохраняет неизменённое начало файла и обновлённый хвост.
func (c *BybitClient) saveHistory(path string, layout *historyLayout, prefix int64, tail []m.KlineData) error {
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".tmp-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	defer tmp.Close()
	if layout != nil {
		if err := layout.check(path); err != nil {
			return err
		}
	}
	if prefix > 0 {
		src, err := os.Open(path)
		if err != nil {
			return err
		}
		_, copyErr := io.CopyN(tmp, src, prefix)
		if err := errors.Join(copyErr, src.Close()); err != nil {
			return err
		}
	}
	if err := c.WriteKlines(tmp, tail); err != nil {
		return err
	}
	if err := tmp.Sync(); err != nil {
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if layout != nil {
		if err := layout.check(path); err != nil {
			return err
		}
	}
	return os.Rename(tmp.Name(), path)
}
