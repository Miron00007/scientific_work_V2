'use strict';

function modelInfo(saved) {
  const {config:c,meta:m}=saved;
  const ref=baseline();
  const diff=differences(saved,ref);
  const spec=state.architectures[c.architecture];
  const network=spec.kind==='network';
  const range=(a,b)=>day(a)+' '+time(a)+' — '+day(b)+' '+time(b);
  return `<h3>${escapeHTML(c.name)} · ${c.timeframe} мин</h3>
    <p>${escapeHTML(c.architecture)} · ${day(saved.created)} ${time(saved.created)} UTC</p>
    <div class="row heading-small">
      <button id="setBase" type="button">Сделать базой</button>
      <button id="starModel" type="button">${favoriteOf(saved)?'★ Избранное':'☆ Сохранить'}</button>
    </div>
    ${ref && ref.saved!==saved ? `<details open><summary>Отличия от ${escapeHTML(recordName(ref.saved))}</summary>
      ${diff.map(text=>'<p>'+escapeHTML(text)+'</p>').join('') || '<p>Те же параметры обучения и входы.</p>'}
    </details>`:''}
    <dl>${facts([
      ['Архитектура',c.architecture],['Параметров',num(m.parameters,0)],['Монет',m.symbols.length],['Обучение',day(c.start)+' — '+day(c.end)],
      ['История',c.history+' мин · '+c.history/c.timeframe+' свечей'],['Шаг решения',c.step+' мин'],
      ['Нейтральная зона','± '+c.margin+' б.п.'],['Признаков',c.features.length],
      ['Лучшая эпоха',m.bestEpoch+' из '+m.losses.length],['Лимит эпох',c.epochs],
      ['Эпох без улучшения',c.patience],['Мин. улучшение',c.minDelta],['Начальное число',c.seed],
      ['Валидация / калибровка',c.validation+'% / '+c.calibration+'%'],
      ...(network?[['Оптимизатор',c.optimizer],['Шаг',c.lr],['Штраф за веса',c.decay],['Размер пакета',c.batch],['Норма градиента',c.clip]]:[])
    ])}</dl>
    <p>${escapeHTML(m.stopReason)}</p>
    ${c.adapt?`<p>Дообучение · ${escapeHTML(c.adapt)} · ${day(m.adaptation.start)} — ${day(m.adaptation.end)} · ${c.adaptEpochs} эпох${network?' · шаг '+c.adaptLr:''} · ${num(m.adaptSamples,0)} окон</p>`:''}
    <details open><summary>${network?'Слои сети':'Устройство модели'}</summary>
      <p>${escapeHTML(spec.description)}</p><pre>${escapeHTML(m.layers)}</pre>
    </details>
    <details><summary>Признаки и нормировка · ${c.features.length}</summary>
      ${Object.entries(state.groups).map(([group,keys])=>{
        const used=keys.filter(k=>c.features.includes(k));
        return used.length?`<p><b>${escapeHTML(group)}</b> · ${used.map(k=>escapeHTML(state.features[k])).join(', ')}</p>`:'';
      }).join('')}
      <div class="scroll"><table><thead><tr><th>Признак</th><th>Среднее</th><th>Ст. отклонение</th></tr></thead>
        <tbody>${m.columns.map(col=>`<tr><td>${escapeHTML(col.name)}</td><td>${num(col.mean,6)}</td><td>${num(col.std,6)}</td></tr>`).join('')}</tbody>
      </table></div>
    </details>
    <details><summary>Потери и ранняя остановка</summary>
      <table><thead><tr><th>Эпоха</th><th>Обучение</th><th>Валидация</th></tr></thead>
        <tbody>${m.losses.map((loss,i)=>`<tr><td>${i+1}${i+1===m.bestEpoch?' · лучшая':''}</td><td>${num(loss,5)}</td><td>${num(m.validationLosses[i],5)}</td></tr>`).join('')}</tbody>
      </table>
    </details>
    <details><summary>Калибровка по горизонтам</summary>
      <div class="scroll"><table><thead><tr><th>Срок</th><th>Верный класс</th><th>Потери</th><th>Темп.</th><th>Метки обучения · вниз / нейтр. / вверх</th></tr></thead>
      <tbody>${m.horizons.map((h,i)=>`<tr><td>${duration(h)}</td><td>${pct(m.validationAccuracy[i])}</td>
        <td>${num(m.validationLoss[i],4)}</td><td>${num(m.temperature[i],3)}</td>
        <td>${m.labelCounts[i].map(v=>num(v,0)).join(' / ')}</td></tr>`).join('')}</tbody></table></div>
    </details>
    <details><summary>Данные и окружение</summary>
      <p>Серия · ${escapeHTML(saved.series)}<br>Версия · ${escapeHTML(saved.id)}</p>
      <p>Обучение · ${num(m.samples,0)} окон · ${range(m.trainFirst,m.trainLast)} UTC</p>
      <p>Валидация · ${num(m.validation,0)} окон · ${range(m.validationFirst,m.validationLast)} UTC</p>
      <p>Калибровка · ${num(m.calibration,0)} окон · ${range(m.calibrationFirst,m.calibrationLast)} UTC</p>
      <p>${m.symbols.map(escapeHTML).join(' · ')}</p>
      <p>${network?'PyTorch '+escapeHTML(m.torch)+' · ':''}${escapeHTML(m.device)} · ${num(m.elapsed,1)} с</p>
      <p>Снимок ${escapeHTML(m.source)}<br>${escapeHTML(m.fingerprint)}</p>
    </details>`;
}

let detailVersion=0, chartSize, candleSize, candleVersion=0;

function backToMatrix() {
  detailVersion++;
  chartSize?.disconnect();
  $('detail').hidden=true;
  $('workspace').hidden=false;
  $('detail').replaceChildren();
}

async function openDetail(saved,horizon) {
  const version=++detailVersion;
  const previous=window.scrollY;

  $('workspace').hidden=true;
  const root=$('detail');
  root.hidden=false;
  root.innerHTML=`<button id="back" class="link">← К сравнению</button>
    <div class="row heading"><div><h1>${escapeHTML(recordName(saved))} · ${duration(horizon)}</h1>
      <p>${escapeHTML(brief(saved.config))} / ${escapeHTML(test.symbol||'Весь рынок')} / ${day(test.start)} — ${day(test.end)} UTC</p></div>
      <button id="inspectModel">Модель и данные</button>
    </div><div id="report" role="status">Загружаем сделки…</div>`;
  $('back').onclick=()=>{backToMatrix();window.scrollTo(0,previous);};
  $('inspectModel').onclick=()=>openEditor('model',saved);
  window.scrollTo(0,0);
  try {
    const {stats:s,points,trades}=await api('detail',{id:saved.id,test,horizon});
    if (version!==detailVersion) return;
    $('report').innerHTML=`<section class="panel analysis">
      <dl class="numbers">${facts([['Чистыми, USDT',money(s.net)],['Просадка, USDT',num(s.drawdown)],
       ['Расходы, USDT',num(s.costs)],['Сделок',num(s.count,0)],['Прибыльных',pct(s.win)],['Монет в сделках',s.tradedSymbols]])}</dl>
      <div class="row"><h3>Результат, USDT</h3><span id="point" class="muted"></span></div>
      <svg id="equity" aria-label="Результат с учётом затрат" role="img"></svg>
      <details><summary>Расчёт и качество прогноза</summary><dl>${facts([
        ['До затрат, USDT',money(s.gross)],['Без лучшей сделки, USDT',money(s.withoutBest)],
        ['Без лучшей монеты, USDT',money(s.withoutSymbol)],['Лучший вклад',s.bestSymbol || '—'],
        ['Лонг на тех же входах, USDT',money(s.baseline)],['Лонг / шорт',s.long+' / '+(s.count-s.long)],
        ['Прогнозы',num(s.signals,0)],['Без исполнения',num(s.noFill,0)],['Оценки без оборота',num(s.forced,0)],
        ['Полный горизонт',num(s.scored,0)],['Верный класс',pct(s.accuracy)],['Потеря',num(s.loss,4)]
      ])}</dl><p class="note">Без лучшей монеты портфель рассчитан заново. Освободившиеся места могут занять другие сигналы.</p>
        <h3>По неделям, USDT</h3><dl>${weekly(points)}</dl>
      </details>
      ${s.forced?`<p class="note">Закрытия по оценке без оборота в конце периода · ${s.forced}</p>`:''}
    </section>
    <section class="panel ledger">
      <div class="row toolbar">
        <h2>Сделки</h2>
        <select id="instrument" aria-label="Фильтр по монете"><option value="">Все монеты</option>
          ${[...new Set(trades.map(t=>t.symbol))].sort().map(k=>`<option>${escapeHTML(k)}</option>`).join('')}
        </select>
        <div class="row navigation"><span id="range"></span>
          <button id="prev" aria-label="Предыдущая страница">←</button><button id="next" aria-label="Следующая страница">→</button></div>
      </div>
      <div class="scroll"><table id="ledger"><thead><tr><th>Монета</th><th>Вход, UTC</th><th>Выход, UTC</th>
        <th>Оценка стороны</th><th>Причина выхода</th><th>Номинал / затраты</th><th>Итог, USDT</th><th></th>
      </tr></thead><tbody id="trades"></tbody></table></div>
      <p id="empty" class="note" hidden>Сделок нет. Проверьте период и условия входа.</p>
    </section>`;
    $('report').querySelector('dd').className=tone(s.net);
    chartSize=new ResizeObserver(()=>drawChart($('equity'),points));
    chartSize.observe($('equity'));
    ledger(trades);
  } catch (error) {
    if (version===detailVersion) $('report').textContent=error.message;
  }
}

function weekly(points) {
  if (!points.length) return '';
  const start = Date.parse(test.start), end = Date.parse(test.end)+86400000;
  const rows = [];
  let j = 0, last = 0;
  for (let from=start; from<end; from+=7*86400000) {
    const until = Math.min(end, from+7*86400000);
    while (j+1 < points.length && points[j+1][0] < until) j++;
    rows.push([day(from).slice(0,5)+' – '+day(until-1).slice(0,5),money(points[j][1]-last)]);
    last=points[j][1];
  }
  return facts(rows);
}

function ledger(trades) {
  let page=0, filtered;
  const limit=12;
  function show() {
    const first=page*limit, last=Math.min(first+limit,filtered.length);
    $('prev').disabled=!page;
    $('next').disabled=last>=filtered.length;
    $('range').textContent=filtered.length?`${first+1}–${last} из ${num(filtered.length,0)}`:'';
    $('ledger').hidden=!filtered.length;
    $('empty').hidden=!!filtered.length;
    $('trades').innerHTML=filtered.slice(first,last).map((t,i)=>`<tr data-i="${first+i}">
      <td><b>${escapeHTML(t.symbol)}</b><small class="${t.side==='long'?'up':'down'}">${t.side==='long'?'↗ Лонг':'↘ Шорт'}</small></td>
      <td data-label="Вход">${stamp(t.entry)}<small>${quote(t.open)}</small></td>
      <td data-label="Выход">${stamp(t.exit)}<small>${quote(t.close)}</small></td>
      <td data-label="Уверенность">${pct(t.confidence)} → ${pct(t.exitConfidence)}</td>
      <td data-label="Причина">${escapeHTML(t.reason)}</td>
      <td data-label="Номинал / затраты">${num(t.amount)}<small>${num(t.costs)}</small></td>
      <td class="${tone(t.net)}"><b>${money(t.net)}</b></td><td><button class="link">Свечи ↗</button></td>
    </tr>`).join('');
  }
  $('instrument').onchange=()=>{
    const k=$('instrument').value;
    filtered=trades.filter(t=>!k || t.symbol===k).reverse();
    page=0;
    show();
  };
  $('prev').onclick=()=>{page--;show();};
  $('next').onclick=()=>{page++;show();};
  $('trades').onclick=e=>{
    const row=e.target.closest('tr');
    if (row) openTrade(filtered[row.dataset.i]);
  };
  $('instrument').onchange();
}

async function openTrade(t) {
  const request=++candleVersion;
  $('trade-title').textContent=t.symbol+' · '+(t.side==='long'?'Лонг':'Шорт')+' · '+money(t.net)+' USDT';
  $('trade-body').innerHTML=`<dl>${facts([
    ['Вход, UTC',stamp(t.entry)+' · '+quote(t.open)],['Выход, UTC',stamp(t.exit)+' · '+quote(t.close)],
    ['Оценка на входе',pct(t.confidence)],['Оценка на выходе',pct(t.exitConfidence)],['Номинал, USDT',num(t.amount)],
    ['До затрат, USDT',money(t.gross)],['Расходы, USDT',num(t.costs)]
  ])}</dl><p>${escapeHTML(t.reason)} · ${duration((t.exit-t.entry)/60000)}</p>
  ${t.entryScores?`<details><summary>Прогноз на входе и выходе</summary>
    <dl>${facts(['Снижение','Нейтрально','Рост'].map((k,i)=>[k,pct(t.entryScores[i])+' → '+pct(t.exitScores[i])]))}</dl>
    <p>Оценки относятся к движению цены за горизонт до расходов.</p></details>`:''}
  <div id="candles">Загружаем минутные свечи…</div>`;
  $('candle').showModal();
  $('candle').onclose=()=>{candleVersion++;candleSize?.disconnect();};
  try {
    const {candles}=await api('candles',{symbol:t.symbol,entry:t.entry,exit:t.exit});
    if (request!==candleVersion) return;
    if (!candles.length) throw new Error('Вокруг сделки нет минутных свечей.');
    $('candles').innerHTML=`<div class="row"><h3 id="candleStep"></h3>
      <div id="focus"><button data-time="entry">Вход</button><button data-time="all">Сделка</button><button data-time="exit">Выход</button></div></div>
      <svg id="ohlc" role="img" aria-label="Минутные свечи вокруг сделки"></svg><p id="prices"></p>`;
    let span;
    const select=key=>{
      const step=key==='all'?Math.max(1,Math.ceil(candles.length/65)):1;
      $('candleStep').textContent='Свечи · '+step+' мин';
      if (key==='all') {
        span=[];
        for (let i=0;i<candles.length;i+=step) {
          const part=candles.slice(i,i+step);
          span.push([part[0][0],part[0][1],Math.max(...part.map(p=>p[2])),Math.min(...part.map(p=>p[3])),part.at(-1)[4]]);
        }
      } else {
        span=candles.filter(p=>Math.abs(p[0]-t[key])<=25*60000);
      }
      for (const b of $('focus').children) b.setAttribute('aria-pressed',String(b.dataset.time===key));
      drawChart($('ohlc'),span,t);
    };
    $('focus').onclick=e=>{if(e.target.dataset.time) select(e.target.dataset.time);};
    select('entry');
    candleSize=new ResizeObserver(()=>drawChart($('ohlc'),span,t));
    candleSize.observe($('ohlc'));
  } catch (error) {
    if (request===candleVersion) $('candles').textContent=error.message;
  }
}

// У свечей и кривой одна временная шкала UTC. Пропуски не заполняем.
function drawChart(svg,data,trade) {
  if (!svg || !svg.clientWidth) return;
  const label=trade?$('prices'):$('point');
  if (!data.length) { svg.replaceChildren(); label.textContent='Нет данных'; return; }
  const width=svg.clientWidth, height=svg.clientHeight;
  const start=data[0][0], interval=data.length>1 ? data[1][0]-start : 60000;
  const end=data.at(-1)[0]+(trade?interval-60000:0);
  const left=10, right=width-85, bottom=height-26, top=28;
  const x=t=>left+(right-left)*(t-start)/Math.max(1,end-start);
  let min=trade?Infinity:0,max=trade?-Infinity:0;
  for (const p of data) {
    min=Math.min(min,p[trade?3:1]);
    max=Math.max(max,p[trade?2:1]);
  }
  const pad=(max-min || Math.abs(max)*.02 || 1)*.06;
  min-=pad;max+=pad;
  const y=v=>bottom-(v-min)/(max-min)*(bottom-top);
  let body='';
  for (let i=0;i<5;i++) {
    const v=min+(max-min)*i/4;
    body+=`<path d="M${left} ${y(v)}H${right}" stroke="#e5e9f1"/><text x="${width-1}" y="${y(v)+4}" text-anchor="end">${trade?quote(v):num(v,Math.abs(v)<100?2:0)}</text>`;
  }
  const ticks=Math.max(2,Math.floor((right-left)/108));
  for (let i=0;i<=ticks;i++) {
    const t=start+(end-start)*i/ticks;
    body+=`<text x="${x(t)}" y="${height-7}" text-anchor="${i===0?'start':i===ticks?'end':'middle'}">${end-start<86400000?time(t):day(t).slice(0,5)}</text>`;
  }
  if (trade) {
    const w=Math.min(11,Math.max(1,(x(start+interval)-left)*.7));
    for (const [t,o,h,l,c] of data) {
      const color=c>=o?'#09836a':'#cd4757';
      body+=`<path d="M${x(t)} ${y(h)}V${y(l)}" stroke="${color}"/>
        <rect x="${x(t)-w/2}" y="${y(Math.max(o,c))}" width="${w}" height="${Math.max(1,Math.abs(y(c)-y(o)))}" fill="${color}"/>`;
    }
    for (const [t,price,title,align] of [[trade.entry,trade.open,'Вход','end'],[trade.exit,trade.close,'Выход','start']]) {
      if (t<start || t>end) continue;
      body+=`<path d="M${x(t)} 19V${bottom}" stroke="#284bd7" stroke-dasharray="3 3"/>
        <circle cx="${x(t)}" cy="${y(price)}" r="4" fill="#284bd7" stroke="white"/>
        <text x="${x(t)}" y="13" fill="#284bd7" text-anchor="${x(t)<45?'start':align}">${title}</text>`;
    }
  } else {
    // На каждом пикселе оставляем оба экстремума в исходном порядке.
    const path=[];
    for (let i=0;i<data.length;) {
      const col=Math.floor(x(data[i][0]));
      let lo=i,hi=i;
      while (i<data.length && Math.floor(x(data[i][0]))===col) {
        if (data[i][1]<data[lo][1]) lo=i;
        if (data[i][1]>data[hi][1]) hi=i;
        i++;
      }
      path.push(Math.min(lo,hi));
      if (lo!==hi) path.push(Math.max(lo,hi));
    }
    path.unshift(0);path.push(data.length-1);
    const line=path.map(i=>x(data[i][0]).toFixed(1)+' '+y(data[i][1]).toFixed(1)).join(' ');
    body+=`<path d="M${left} ${y(0)}H${right}" stroke="#99a7bd" stroke-dasharray="4 4"/>
      <path d="M${line}" stroke="#3156e0" fill="none" stroke-width="1.8" stroke-linejoin="round"/>`;
  }
  svg.innerHTML=body+'<path stroke="#64758b" stroke-dasharray="3 4"/>';
  function show(t) {
    let lo=0,hi=data.length-1;
    while (lo<hi) {
      const mid=(lo+hi)>>1;
      if (data[mid][0]<t) lo=mid+1; else hi=mid;
    }
    if (lo && t-data[lo-1][0]<data[lo][0]-t) lo--;
    const p=data[lo];
    label.textContent=stamp(p[0])+' UTC · '+(trade?['Откр.','Макс.','Мин.','Закр.'].map((k,i)=>k+' '+quote(p[i+1])).join('  ·  '):money(p[1])+' USDT');
    svg.lastElementChild.setAttribute('d',`M${x(p[0])} ${top}V${bottom}`);
  }
  svg.onpointermove=e=>show(start+(e.clientX-svg.getBoundingClientRect().left-left)/(right-left)*(end-start));
  show(trade?trade[$('focus').querySelector('[aria-pressed=true]').dataset.time] ?? start:end);
}

