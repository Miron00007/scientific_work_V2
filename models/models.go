package models

import "encoding/json"

// Структура ответа OHLCV + Turnover
type OHLCVTResponse struct {
	RetCode int    `json:"retCode"`
	RetMsg  string `json:"retMsg"`
	Result  struct {
		Symbol   string     `json:"symbol"`
		Category string     `json:"category"`
		List     [][]string `json:"list"`
	} `json:"result"`
	RetExtInfo json.RawMessage `json:"retExtInfo"`
	Time       int64           `json:"time"`
}

/* Пример ответа
{
	"retCode":0,
	"retMsg":"OK",
	"result":{
		"symbol":"BTCUSDT",
		"category":"linear",
		"list":[
			["1760439420000","110594.9","110640","110583","110590.9","79.476","8791062.2114"]
		]
	},
	"retExtInfo":{},
	"time":1760439459154
}
*/

// Структура ответа Bybit /v5/market/instruments-info
// Статическая информация монеты
type StatCoinResponse struct {
	RetCode int    `json:"retCode"`
	RetMsg  string `json:"retMsg"`
	Result  struct {
		Category string `json:"category"`
		List     []struct {
			Symbol          string `json:"symbol"`
			ContractType    string `json:"contractType"`
			Status          string `json:"status"`
			BaseCoin        string `json:"baseCoin"`
			QuoteCoin       string `json:"quoteCoin"`
			LaunchTime      string `json:"launchTime"`
			DeliveryTime    string `json:"deliveryTime"`
			DeliveryFeeRate string `json:"deliveryFeeRate"`
			PriceScale      string `json:"priceScale"`
			LeverageFilter  struct {
				MinLeverage  string `json:"minLeverage"`
				MaxLeverage  string `json:"maxLeverage"`
				LeverageStep string `json:"leverageStep"`
			} `json:"leverageFilter"`
			PriceFilter struct {
				MinPrice string `json:"minPrice"`
				MaxPrice string `json:"maxPrice"`
				TickSize string `json:"tickSize"`
			} `json:"priceFilter"`
			LotSizeFilter struct {
				MaxOrderQty         string `json:"maxOrderQty"`
				MinOrderQty         string `json:"minOrderQty"`
				QtyStep             string `json:"qtyStep"`
				PostOnlyMaxOrderQty string `json:"postOnlyMaxOrderQty"`
				MaxMktOrderQty      string `json:"maxMktOrderQty"`
				MinNotionalValue    string `json:"minNotionalValue"`
			} `json:"lotSizeFilter"`
			UnifiedMarginTrade bool   `json:"unifiedMarginTrade"`
			FundingInterval    int    `json:"fundingInterval"`
			SettleCoin         string `json:"settleCoin"`
			CopyTrading        string `json:"copyTrading"`
			UpperFundingRate   string `json:"upperFundingRate"`
			LowerFundingRate   string `json:"lowerFundingRate"`
			IsPreListing       bool   `json:"isPreListing"`
			PreListingInfo     struct {
				CurAuctionPhase string `json:"curAuctionPhase"`
				Phases          []struct {
					Phase     string `json:"phase"`
					StartTime string `json:"startTime"`
					EndTime   string `json:"endTime"`
				} `json:"phases"`
			} `json:"preListingInfo"`
			RiskParameters struct {
				PriceLimitRatioX string `json:"priceLimitRatioX"`
				PriceLimitRatioY string `json:"priceLimitRatioY"`
			} `json:"riskParameters"`
			DisplayName         string `json:"displayName"`
			SymbolType          string `json:"symbolType"`
			ForbidUplWithdrawal bool   `json:"forbidUplWithdrawal"`
		} `json:"list"`
		NextPageCursor string `json:"nextPageCursor"`
	} `json:"result"`
	RetExtInfo json.RawMessage `json:"retExtInfo"`
	Time       int64           `json:"time"`
}

/* Пример ответа
{
	"retCode":0,
	"retMsg":"OK",
	"result":{
		"category":"linear",
		"list":[
			{
				"symbol":"BTCUSDT",
				"contractType":"LinearPerpetual",
				"status":"Trading",
				"baseCoin":"BTC",
				"quoteCoin":"USDT",
				"launchTime":"1584230400000",
				"deliveryTime":"0",
				"deliveryFeeRate":"",
				"priceScale":"2",
				"leverageFilter":{
					"minLeverage":"1",
					"maxLeverage":"100.00",
					"leverageStep":"0.01"
				},
				"priceFilter":{
					"minPrice":"0.10",
					"maxPrice":"1999999.80",
					"tickSize":"0.10"
				},
				"lotSizeFilter":{
					"maxOrderQty":"1190.000",
					"minOrderQty":"0.001",
					"qtyStep":"0.001",
					"postOnlyMaxOrderQty":"1190.000",
					"maxMktOrderQty":"119.000",
					"minNotionalValue":"5"
				},
				"unifiedMarginTrade":true,
				"fundingInterval":480,
				"settleCoin":"USDT",
				"copyTrading":"both",
				"upperFundingRate":"0.005",
				"lowerFundingRate":"-0.005",
				"isPreListing":false,
				"preListingInfo":null,
				"riskParameters":{
					"priceLimitRatioX":"0.01",
					"priceLimitRatioY":"0.02"
				},
				"displayName":"",
				"symbolType":"",
				"forbidUplWithdrawal":false
			}
		],
		"nextPageCursor":""
	},
	"retExtInfo":{},
	"time":1761395710365
}
*/

// Структура ответа Bybit /v5/market/tickers
// Динамическая информация монеты (одна монета ~480 byte)
type DynCoinsResponse struct {
	RetCode int    `json:"retCode"`
	RetMsg  string `json:"retMsg"`
	Result  struct {
		Category string `json:"category"`
		List     []struct {
			Symbol                 string `json:"symbol"`
			LastPrice              string `json:"lastPrice"`
			IndexPrice             string `json:"indexPrice"`
			MarkPrice              string `json:"markPrice"`
			PrevPrice24h           string `json:"prevPrice24h"`
			Price24hPcnt           string `json:"price24hPcnt"`
			HighPrice24h           string `json:"highPrice24h"`
			LowPrice24h            string `json:"lowPrice24h"`
			PrevPrice1h            string `json:"prevPrice1h"`
			OpenInterest           string `json:"openInterest"`
			OpenInterestValue      string `json:"openInterestValue"`
			Turnover24h            string `json:"turnover24h"`
			Volume24h              string `json:"volume24h"`
			FundingRate            string `json:"fundingRate"`
			NextFundingTime        string `json:"nextFundingTime"`
			PredictedDeliveryPrice string `json:"predictedDeliveryPrice"`
			BasisRate              string `json:"basisRate"`
			DeliveryFeeRate        string `json:"deliveryFeeRate"`
			DeliveryTime           string `json:"deliveryTime"`
			Ask1Size               string `json:"ask1Size"`
			Bid1Price              string `json:"bid1Price"`
			Ask1Price              string `json:"ask1Price"`
			Bid1Size               string `json:"bid1Size"`
			Basis                  string `json:"basis"`
			PreOpenPrice           string `json:"preOpenPrice"`
			PreQty                 string `json:"preQty"`
			CurPreListingPhase     string `json:"curPreListingPhase"`
			FundingIntervalHour    string `json:"fundingIntervalHour"`
			BasisRateYear          string `json:"basisRateYear"`
			FundingCap             string `json:"fundingCap"`
		} `json:"list"`
		NextPageCursor string `json:"nextPageCursor"`
	} `json:"result"`
	RetExtInfo json.RawMessage `json:"retExtInfo"`
	Time       int64           `json:"time"`
}

/* Пример ответа
{
	"retCode":0,
	"retMsg":"OK",
	"result":{
		"category":"linear",
		"list":[
    		{
        		"symbol": "ZRXUSDT",
        		"lastPrice": "0.1962",
        		"indexPrice": "0.1964",
        		"markPrice": "0.1962",
        		"prevPrice24h": "0.1957",
        		"price24hPcnt": "0.002554",
        		"highPrice24h": "0.2010",
        		"lowPrice24h": "0.1935",
        		"prevPrice1h": "0.1960",
        		"openInterest": "5537362",
        		"openInterestValue": "1086430.42",
        		"turnover24h": "365425.9659",
        		"volume24h": "1856543.0000",
        		"fundingRate": "0.0001",
        		"nextFundingTime": "1761408000000",
        		"predictedDeliveryPrice": "",
        		"basisRate": "",
        		"deliveryFeeRate": "",
        		"deliveryTime": "0",
        		"ask1Size": "6098",
        		"bid1Price": "0.1960",
        		"ask1Price": "0.1962",
        		"bid1Size": "26712",
        		"basis": "",
        		"preOpenPrice": "",
        		"preQty": "",
        		"curPreListingPhase": "",
        		"fundingIntervalHour": "8",
        		"basisRateYear": "",
        		"fundingCap": "0.025"
    		}
    	]
	},
	"retExtInfo": {},
	"time": 1761402499979
}
*/

// Структура достаточных данных о монете
type CoinData struct {
	Name   string
	Status string
	// Существуют Last/Index/Mark price, но здесь мы пишем Last
	// отличия от других в среднем +0.05% и +0.002%
	Price        float64
	HighPrice24h float64
	LowPrice24h  float64

	// Фальсифицированный t=v*p различается в среднем на 1.5% от истинного
	Turnover24h float64
	Volume24h   float64
	Growth24h   float64

	// Фандинг данные
	FundingRate     float64
	FundingCap      float64
	NextFundingTime int64
	FundingInterval int64 // В минутах (тикер отдаёт часы - умножаем на 60)

	// Цена открытых позиций
	OpenInterest    float64
	OpenInterestUsd float64

	// Цена спроса и предложения
	AskPrice float64
	BidPrice float64

	LaunchTime   int64
	DeliveryTime int64
	Time         int64 // (t1 + t2) / 2
}

// Структура необходимых данных о монете
type CoinDataTrim struct {
	Name        string
	Turnover24h float64
	Volume24h   float64
	Growth24h   float64
}

// Структура ответа на GetKline
// Пропуск значения = NaN, а не 0 (PI == 0 - валиден!)
type KlineData struct {
	Time     int64 // Миллисекунд с начала Unix (UTC)
	Open     float64
	High     float64
	Low      float64
	Close    float64
	Volume   float64 // Сколько монет
	Turnover float64 // На какую сумму
	// --- довесок: позиционка и базис ---
	OI  float64 // Open interest в монетах (сетка 5min, as-of)
	PI  float64 // Premium index - ставка, не цена (сетка 1min)
	LSP float64 // Long/Short по числу держателей (account-ratio, 5min)
}

// Точка временного ряда довеска
type Point struct {
	Time int64
	Val  float64
}

// Структура ответа Bybit /v5/market/open-interest
type OpenInterestResponse struct {
	RetCode int    `json:"retCode"`
	RetMsg  string `json:"retMsg"`
	Result  struct {
		Symbol   string `json:"symbol"`
		Category string `json:"category"`
		List     []struct {
			OpenInterest       string `json:"openInterest"`
			SingleOpenInterest string `json:"singleOpenInterest"`
			Timestamp          string `json:"timestamp"`
		} `json:"list"`
		NextPageCursor string `json:"nextPageCursor"`
	} `json:"result"`
	Time int64 `json:"time"`
}

// Структура ответа Bybit /v5/market/account-ratio
// buyRatio/sellRatio - доля ДЕРЖАТЕЛЕЙ, не объёма
type AccountRatioResponse struct {
	RetCode int    `json:"retCode"`
	RetMsg  string `json:"retMsg"`
	Result  struct {
		List []struct {
			Symbol    string `json:"symbol"`
			BuyRatio  string `json:"buyRatio"`
			SellRatio string `json:"sellRatio"`
			Timestamp string `json:"timestamp"`
		} `json:"list"`
		NextPageCursor string `json:"nextPageCursor"`
	} `json:"result"`
	Time int64 `json:"time"`
}

// Структура ответа Bybit /v5/market/premium-index-price-kline
// list[i] = [start, open, high, low, close] - это СТАВКИ
type PremiumIndexResponse struct {
	RetCode int    `json:"retCode"`
	RetMsg  string `json:"retMsg"`
	Result  struct {
		Symbol   string     `json:"symbol"`
		Category string     `json:"category"`
		List     [][]string `json:"list"`
	} `json:"result"`
	Time int64 `json:"time"`
}
