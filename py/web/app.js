'use strict';

const $ = id => document.getElementById(id);
const escapeHTML = value => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[c]);
const num = (v, places = 2) => v == null ? '—' : v.toLocaleString('ru-RU', {minimumFractionDigits:places, maximumFractionDigits:places});
const pct = v => v == null ? '—' : num(v * 100, 1) + '%';
const money = v => (v > 0 ? '+' : '') + num(v);
const tone = v => v < 0 ? 'down' : v > 0 ? 'up' : '';
const quote = v => num(v, Math.max(2, Math.min(9, 5 - Math.floor(Math.log10(Math.abs(v)||1)))));
const iso = t => new Date(t).toISOString();
const day = t => iso(t).slice(0, 10).split('-').reverse().join('.');
const time = t => iso(t).slice(11, 16);
const stamp = t => day(t).slice(0, 5) + ' ' + time(t);
const addDays = (date, n) => iso(Date.parse(date) + n * 86400000).slice(0, 10);
const facts = list => list.map(([k, v]) => `<div><dt>${k}</dt><dd>${escapeHTML(v)}</dd></div>`).join('');
async function api(route, body) {
  const response = await fetch('/api/' + route, body ? {
    method:'POST', headers:{'Content-Type':'application/json','X-V2':'1'}, body:JSON.stringify(body)
  } : {cache:'no-store'});
  const data = await response.json();
  if (!response.ok || data.error) throw new Error(data.error || 'Не удалось получить данные');
  return data;
}

function notify(error, target = 'error') {
  $(target).hidden = !error;
  $(target).textContent = error?.message || '';
}

// Редактор. Параметры модели берутся из реестра на сервере.
function field(name, label, value, options = {}) {
  const {min, max, step = 1, choices, type = 'number', wide = false, size=48} = options;
  const control = choices
    ? `<select name="${name}">${choices.map(v => `<option ${v === value ? 'selected' : ''}>${escapeHTML(v)}</option>`).join('')}</select>`
    : `<input required type="${type}" name="${name}" value="${escapeHTML(value)}" ${type === 'text' ? `maxlength="${size}"` : `step="${step}" min="${min}" max="${max}"`}>`;
  return `<label class="${wide ? 'wide' : ''}">${escapeHTML(label)}${control}</label>`;
}
const pick = (name,label,v,choices) => field(name,label,v,{choices});
const number = (name,label,v,min,max,step) => field(name,label,v,{min,max,step});
const dateField = (name,label,v) => field(name,label,v,{type:'date', min:'2010-01-01', max:'2100-01-01'});
const control = key => $('form').elements.namedItem(key);


let state, test, bounds, busy, editor, source;
let rows=[], order={field:null}, favoritesOnly=false;
const duration = m => m % 60 ? m+' мин' : m/60+' ч';
const rates = {both:'Оба направления',long:'Только лонг',short:'Только шорт'};

const brief = c => `${c.architecture} · ${c.timeframe} мин × ${c.history/c.timeframe} · ${c.features.length} призн.${c.adapt?' · +'+c.adapt:''}`;

const recordName = s => s.config.name+(s.config.adapt?' + '+s.config.adapt:'');
const favoriteOf = s => state.favorites[s.id];
const sameTest = (a,b) => a && b && Object.keys(a).every(k=>a[k]===b[k]);
const optionsList = (id,initial,choices) => {
  const select=$(id), previous=select.value;
  select.replaceChildren(new Option(initial,''));
  for (const [value,name] of choices) select.add(new Option(name,value));
  if (choices.some(([key])=>String(key)===previous)) select.value=previous;
};

function lock(value) {
  busy=value;
  for (const id of ['new','configure','runAll','submit','secondary','restore']) {
    if ($(id)) $(id).disabled=busy || !state;
  }
}

// У готовых результатов всегда те же торговые условия, что у текущей матрицы.
function prepareRows(cache) {
  rows=state.models.map(saved=>({saved,cells:cache?.[saved.id]}));
  const targets=rows;
  const labels=targets.map(({saved})=>{
    const c=saved.config;
    return `${recordName(saved)} · ${c.timeframe} мин · ${c.features.length} вх.`;
  });
  const counts=new Map();
  for (const label of labels) counts.set(label,(counts.get(label)||0)+1);
  const versions=targets.map(({saved},i)=>{
    const label=labels[i];
    return [saved.id,counts.get(label)>1?label+' · '+stamp(saved.created):label];
  });
  optionsList('base','Без базы',versions);
  optionsList('family','Все архитектуры',[...new Set(state.models.map(s=>s.config.architecture))].sort().map(a=>[a,a]));
  optionsList('tf','Все интервалы',[[1,'1 мин'],[5,'5 мин']]);
  if ((favoritesOnly && !Object.keys(state.favorites).length)) resetFilters();
  const active=state.symbols.filter(s=>s.first<=test.end && s.last>=test.start).length;
  $('subtitle').textContent=`${test.symbol || 'Весь рынок · '+active+' из '+state.symbols.length+' монет'}   /   ${day(test.start)} — ${day(test.end)} UTC`;
  const size=test.sizing==='confidence' ? num(test.minimum)+'–'+num(test.amount)+' USDT по уверенности':num(test.amount)+' USDT на позицию';
  $('summary').textContent=[rates[test.side],size,'Лимит позиций '+test.slots,
    'Вход '+pct(test.entry)+' · выход '+pct(test.exit),test.take?'Цель '+test.take+' б.п.':'',test.stop?'Стоп '+test.stop+' б.п.':'',
    'Комиссия '+test.fee+' б.п. за сторону','Спред '+test.spread+' б.п.','Фандинг '+test.funding+' б.п. за 8 ч'].filter(Boolean).join('   /   ');
  renderMatrix();
  return targets;
}

function resetFilters() {
  favoritesOnly=false;
  $('favorites').setAttribute('aria-pressed','false');
  $('family').value=$('tf').value='';
}

async function check(cache) {
  lock(true);
  try {
    const targets=prepareRows(cache);
    for (const [i,row] of targets.entries()) {
      if (row.cells) continue;
      $('status').textContent=`Проверка ${i+1} из ${targets.length} · ${recordName(row.saved)}`;
      try {
        const data=await api('test',{id:row.saved.id,test});
        row.cells=data.results;
      } catch (error) { row.error=error.message; }
      renderMatrix();
    }
    const done=targets.filter(row=>row.cells).length;
    $('status').textContent=`Проверено ${done} из ${targets.length}`;
  } finally { lock(false); }
}

async function load() {
  lock(true);
  try {
    let last='';
    while (true) {
      state=await api('state');
      const job=state.job;
      if (job?.busy && job.test) test=job.test;
      test ||= state.test;
      bounds={first:state.symbols.map(s=>s.first).sort()[0],last:state.symbols.map(s=>s.last).sort().at(-1)};
      $('workspace').hidden=!$('detail').hidden;
      $('progress').hidden=!job?.busy;
      const cache=sameTest(state.test,test)?state.matrix:sameTest(job?.test,test)?job.matrix:null;
      if (!job?.busy) {
        if (job?.error) notify(new Error(job.error));
        else if (state.skipped?.length) notify(new Error('Не удалось прочитать веса '+state.skipped.join(', ')));
        await check(cache);
        return;
      }
      $('stage').textContent=`${job.completed} / ${job.total} · ${job.message}`;
      $('stopJob').hidden=false;
      document.querySelector('progress').value=job.progress;
      const version=state.models.length+' / '+Object.keys(cache||{}).length;
      if (version!==last) {
        prepareRows(cache);
        $('status').textContent='Готово результатов · '+rows.filter(r=>r.cells).length;
        last=version;
      }
      await new Promise(resolve=>setTimeout(resolve,2000));
    }
  } catch (error) {
    notify(error);
    $('progress').hidden=true;
  } finally { lock(false); }
}


// Общая база сравнения не зависит от текущего фильтра.
function baseline() {
  return rows.find(row=>row.saved.id===$('base').value);
}

function visibleRows() {
  const {field,asc} = order;
  const family = $('family').value;
  const tf = +$('tf').value;
  const subset = rows.filter(({saved:s}) => {
    if (favoritesOnly && !favoriteOf(s)) return false;
    if (family && s.config.architecture !== family) return false;
    if (tf && s.config.timeframe !== tf) return false;
    return true;
  });
  const metric = $('metric').value;
  return subset.sort((a,b) => {
    if (!field) {
      const first=a.saved.config, second=b.saved.config;
      return first.architecture.localeCompare(second.architecture) ||
        first.timeframe-second.timeframe || first.features.length-second.features.length;
    }
    const value = row => field==='name'?recordName(row.saved):row.cells?.[field]?.[metric];
    const x=value(a), y=value(b);
    if (x==null || y==null) return (x==null)-(y==null);
    return (asc?1:-1) * (field==='name'?x.localeCompare(y,'ru'):x-y);
  });
}

function differences(saved,reference,compact=false) {
  const c=saved.config, other=reference?.saved.config;
  if (!c || !other || saved===reference.saved) return [];
  const result=[];
  const fields={architecture:'Архитектура',timeframe:'Свеча, мин',history:'История, мин',step:'Шаг решения, мин',validation:'Валидация, %',patience:'Эпох без улучшения',minDelta:'Мин. улучшение',
    start:'Начало',end:'Конец',margin:'Нейтральная зона',epochs:'Лимит эпох',
    optimizer:'Оптимизатор',batch:'Пакет',lr:'Шаг',decay:'Штраф',clip:'Порог градиента',seed:'Начальное число',
    calibration:'Калибровка',adapt:'Дообучение',adaptDays:'Дней',adaptEpochs:'Эпох',adaptLr:'Шаг дообучения'};
  const show = v=>v===''?'нет':v;
  for (const [k,label] of Object.entries(fields)) {
    if (!c.adapt && !other.adapt && k.startsWith('adapt')) continue;
    if (state.architectures[c.architecture].kind==='table' && ['optimizer','batch','lr','decay','clip'].includes(k)) continue;
    if (other[k]!==c[k]) result.push(label+' '+show(other[k])+' → '+show(c[k]));
  }
  for (const [keys,from,label] of [[c.features,other.features,'Добавлены'],[other.features,c.features,'Убраны']]) {
    const changed = keys.filter(k=>!from.includes(k)).map(k=>state.features[k]);
    if (changed.length) result.push(label+' · '+(compact?changed.length+' вх.':changed.join(', ')));
  }
  if (saved.meta.samples!==reference.saved.meta.samples) result.push('Окон обучения '+num(reference.saved.meta.samples,0)+' → '+num(saved.meta.samples,0));
  return result;
}

function inputSummary(saved,reference) {
  const c=saved.config;
  if (reference?.saved.config && reference.saved!==saved) {
    const changes=differences(saved,reference,true);
    if (!changes.length) return ['Те же параметры','Другая версия весов'];
    return changes.length===1 ? [changes[0],'1 отличие'] : changes;
  }
  const key=Object.keys(state.presets).find(k=>state.presets[k].length===c.features.length && c.features.every(code=>state.presets[k].includes(code)));
  return [`${key||'Свой набор'} · ${duration(c.history)}`,`Шаг ${c.step} мин · эпоха ${saved.meta.bestEpoch} из ${saved.meta.losses.length}`];
}

function renderMatrix() {
  const metric=$('metric').value;
  const reference=baseline();
  const shown=visibleRows();
  const decimals=metric==='loss'?4:['count','tradedSymbols'].includes(metric)?0:2;
  const percentage=['win','accuracy'].includes(metric);
  const signed=['net','baseline','withoutBest','withoutSymbol','gross'].includes(metric);
  function delta(value,basis) {
    if (value==null || basis==null) return '—';
    const change=value-basis;
    const prefix=change>0?'+':'';
    return prefix+(percentage?num(change*100)+' п.п.':num(change,decimals));
  }
  const format = v=>v==null?'—':percentage?pct(v):signed?money(v):num(v,decimals);
  const maximum=Math.max(1,...shown.flatMap(r=>Object.values(r.cells || {}).map(s=>Math.abs(s[metric] || 0))));
  function heading(field,label) {
    const active=order.field===field;
    return `<th scope="col" aria-sort="${active ? order.asc?'ascending':'descending' : 'none'}">
      <button data-sort="${field}">${label}<span>${active ? order.asc?'↑':'↓' : '↕'}</span></button></th>`;
  }
  const headers=state.horizons.map(h=>heading(String(h),duration(h)));
  let html='<thead><tr>'+heading('name','Модель и интервал')+
    `<th scope="col" class="inputs">${reference?'Отличия от базы':'Входы и обучение'}</th>`+headers.join('')+'</tr></thead><tbody>';
  let previous;
  for (const row of shown) {
    const {saved,cells,error}=row;
    const c=saved.config, i=rows.indexOf(row);

    const divider=!order.field && previous && previous!==c?.architecture;
    previous=c?.architecture;
    const pinned=favoriteOf(saved);
    const title=`${c.architecture} · ${day(c.start)} — ${day(c.end)} · ${stamp(saved.created)} UTC`;
    const name=pinned?.name||recordName(saved);
    const note=(c.architecture===name?'':c.architecture+' · ')+c.timeframe+' мин · '+c.features.length+' вх.';
    const inputs=inputSummary(saved,reference);
    const first=`<th scope="row"><div class="row">
      <button class="star" data-save="${i}" aria-label="Избранное · ${escapeHTML(name)}" title="${pinned?'Сохранённые условия':'Сохранить с условиями'}" aria-pressed="${!!pinned}">${pinned?'★':'☆'}</button>
      <button title="${escapeHTML(title)}" data-model="${i}">
        <b>${escapeHTML(name)}</b><small>${escapeHTML(note)}</small>
      </button></div></th>
      <td class="inputs"><button data-model="${i}" title="${escapeHTML(inputs.join(' · '))}">
        <b>${escapeHTML(inputs[0])}</b><small>${escapeHTML(inputs.slice(1).join(' · '))}</small>
      </button></td>`;
    const pending=`<td class="pending" colspan="${headers.length}">${escapeHTML(error || 'Ожидает проверки…')}</td>`;
    const values=cells?state.horizons.map(h=>{
      const s=cells[h];
      if (!s) return '<td class="unavailable" title="Горизонт не кратен интервалу модели">—</td>';
      const v=s[metric];
      const label=reference ? (row===reference?'База':delta(v,reference.cells?.[h]?.[metric])) :
        metric==='count'?money(s.net)+' USDT':num(s.count,0)+' / '+s.tradedSymbols;
      const hint=`${name} · ${duration(h)} · чистыми ${money(s.net)} USDT · сделок ${s.count} · монет ${s.tradedSymbols} · просадка ${num(s.drawdown)} USDT`;
      return `<td><button class="cell ${signed?tone(v):''}" data-row="${i}" data-h="${h}" title="${escapeHTML(hint)}"
        aria-label="${escapeHTML(hint)}" style="--share:${100*Math.abs(v||0)/maximum}%">
        <b>${format(v)}</b><small>${label}${s.forced?' *':''}</small></button></td>`;
    }).join(''):pending;
    html+=`<tr class="${row===reference?'base':''} ${divider?'divider':''}">${first}${values}</tr>`;
  }
  if (!shown.length) html+=`<tr><td class="empty" colspan="${headers.length+2}">${favoritesOnly?'Сохраните вариант со звездой или отключите фильтр.':rows.length?'Нет моделей с такими параметрами.':'Выберите «Обучить варианты», чтобы добавить модели.'}</td></tr>`;
  $('matrix').innerHTML=html+'</tbody>';
  const forced=shown.some(r=>Object.values(r.cells||{}).some(s=>s.forced));
  const legend=reference?'Снизу — разница с базой.':metric==='count'?'Снизу — чистый результат.':'Снизу — сделки / монеты.';
  $('footnote').textContent=shown.length+' из '+rows.length+' · '+legend+
    ' Название открывает параметры, число — сделки.'+(forced?' * Закрытия по оценке без оборота.':'');
}

$('metric').onchange=$('base').onchange=$('family').onchange=$('tf').onchange=renderMatrix;
$('favorites').onclick=()=>{
  favoritesOnly=!favoritesOnly;
  $('favorites').setAttribute('aria-pressed',String(favoritesOnly));
  renderMatrix();
};
$('matrix').onclick=event=>{
  const button=event.target.closest('button');
  if (!button) return;
  const {sort,row,h,model,save}=button.dataset;
  if (sort) {
    const isCurrent=order.field===sort;
    const startAscending=sort==='name'||['loss','costs','drawdown'].includes($('metric').value);
    order=isCurrent && order.asc!==startAscending ? {field:null} : {field:sort,asc:isCurrent?!order.asc:startAscending};
    renderMatrix();
    $('matrix').querySelector(`[data-sort="${sort}"]`).focus({preventScroll:true});
  } else if (row!==undefined) {
    openDetail(rows[row].saved,+h);
  } else if (save!==undefined) {
    openEditor('save',rows[save].saved);
  } else if (model!==undefined) {
    const saved=rows[model].saved;
    openEditor('model',saved);
  }
};

function selectMap(key,label,v,options) {
  return `<label>${label}<select name="${key}">${Object.entries(options).map(([k,title])=>
    `<option value="${escapeHTML(k)}" ${k===v?'selected':''}>${escapeHTML(title)}</option>`).join('')}</select></label>`;
}
function symbols(defaultName) {
  return Object.fromEntries([['',defaultName],...state.symbols.map(s=>[s.name,s.name])]);
}
function conditions(t) {
  return `<div class="grid">
    ${dateField('testStart','Начало',t.start)}${dateField('testEnd','Конец включительно',t.end)}
    ${selectMap('symbol','Инструмент',t.symbol,symbols('Весь рынок'))}
    ${selectMap('side','Направление',t.side,rates)}
    ${selectMap('sizing','Размер позиции',t.sizing,{confidence:'По уверенности',fixed:'Фиксированный'})}
    ${number('minimum','Минимум, USDT',t.minimum,0,100000,'any')}
    ${number('amount','Номинал, USDT',t.amount,1,100000,'any')}
    ${number('slots','Открытых позиций',t.slots,1,100)}
    ${number('take','Тейк-профит, б.п.',t.take,0,10000,'any')}
    ${number('stop','Стоп-лосс, б.п.',t.stop,0,10000,'any')}
  </div>
  <p>При пороге входа размер равен минимуму, при 100% уверенности — полному номиналу.</p>
  <p>Период 1–90 дней в UTC. После обучения нужен день отступа. Ноль отключает тейк или стоп. Проверка по дискретной цене.</p>
  <h3>Уверенность модели</h3>
  <div class="grid">
    ${number('entry','Вход, %',+(t.entry*100).toFixed(8),0,100,'any')}
    ${number('exit','Выход, %',+(t.exit*100).toFixed(8),0,100,'any')}
  </div>
  <h3>Расходы</h3>
  <div class="grid">
    ${number('fee','Комиссия за сторону, б.п.',t.fee,0,100,'any')}
    ${number('spread','Спред за оборот, б.п.',t.spread,0,100,'any')}
    ${number('funding','Фандинг за 8 часов, б.п.',t.funding,0,100,'any')}
  </div><p>Один базисный пункт равен 0,01%.</p>`;
}

function adaptation(c,required) {
  return `<p>Для выбранной монеты будут отдельные веса. На остальных сохраняются общие.</p>
    <div class="grid">
      ${selectMap('adapt','Монета',c.adapt,symbols(required?'Выберите монету':'Отключено'))}
      ${number('adaptDays','Последних дней',c.adaptDays,1,180)}
      ${number('adaptEpochs','Эпохи',c.adaptEpochs,1,20)}
      ${number('adaptLr','Шаг обучения',c.adaptLr,.000001,.02,'any')}
    </div>`;
}


let sets, activeSet;
const ticks = (key,choices,selected) => choices.map(k=>
  `<label class="tick"><input type="checkbox" name="${key}" value="${escapeHTML(k)}" ${selected.includes(k)?'checked':''}>${escapeHTML(k)}</label>`).join('');

function training(c) {
  const keys=Object.keys(state.architectures);
  const variants=source?[c.timeframe]:[1,5];
  sets=[{name:'Вариант 1',features:new Set(c.features)}];
  activeSet=0;
  return `<div class="grid">${field('name','Название модели',c.name,{type:'text',wide:true})}</div>
    <div class="row heading-small"><h3>Архитектуры</h3><label class="tick"><input type="checkbox" id="all">Все</label></div>
    <div id="networks">${ticks('architecture',keys,[c.architecture])}</div>
    <p id="networkInfo"></p>
    <div class="row heading-small"><h3>Свечи</h3>
      <label class="tick"><input type="checkbox" value="1" name="tf" ${variants.includes(1)?'checked':''}>1 мин</label>
      <label class="tick"><input type="checkbox" value="5" name="tf" ${variants.includes(5)?'checked':''}>5 мин</label>
    </div>
    <div class="grid">
      ${number('history','Глубина истории, мин',c.history,30,720,5)}
      ${selectMap('step','Шаг решения',c.step>c.timeframe?'5':'1',{'5':'Каждые 5 минут','1':'На каждой свече'})}
    </div>
    <p id="windowInfo"></p>
    <section class="featureEditor">
      <div class="row heading-small"><h3>Входы модели</h3><button class="link" id="cloneSet" type="button">+ Копия набора</button></div>
      <div class="row" id="setTabs"></div>
      <div class="row" id="setName">
        <input aria-label="Название набора" maxlength="32" id="variant" placeholder="Название набора">
        <button id="removeSet" type="button">Удалить набор</button>
      </div>
      <div class="row">
        <select id="preset" aria-label="Заменить набор">
          <option value="">Заменить набор…</option>
          ${Object.keys(state.presets).map((k,i)=>`<option value="${i}">${escapeHTML(k)} · ${state.presets[k].length}</option>`).join('')}
          <option value="all">Все признаки</option><option value="none">Снять выбор</option>
        </select>
        <input type="search" id="search" aria-label="Найти признаки" placeholder="Найти признаки">
      </div>
      <div id="groups"></div>
    </section>
    <h3>Обучение · весь рынок</h3>
    <p>${state.symbols.length} монет · ${day(bounds.first)} — ${day(bounds.last)} UTC. Минимум 14 дней.</p>
    <div class="grid">
      ${dateField('start','Начало',c.start)}${dateField('end','Конец включительно',c.end)}
      ${number('epochs','Лимит эпох',c.epochs,1,100)}
      ${number('patience','Эпох без улучшения',c.patience,1,10)}
      ${number('minDelta','Мин. улучшение',c.minDelta,0,.1,'any')}
      ${number('margin','Нейтральная зона, ± б.п.',c.margin,0,300)}
    </div>
    <p>Для оценки на следующих датах сохраняются веса лучшей эпохи по потерям на валидации.</p>
    <details><summary>Разбиение и оптимизация</summary>
      <div class="grid">
        ${number('validation','Валидация, %',c.validation,2,30)}
        ${number('calibration','Калибровка, %',c.calibration,2,30)}
        ${number('seed','Начальное число',c.seed,0,999999)}
      </div>
      <section id="networkOptions">
        <p>Для нейросетей</p>
        <div class="grid">
          ${pick('optimizer','Оптимизатор',c.optimizer,['AdamW','Adam','SGD'])}
          ${pick('batch','Размер пакета',c.batch,[64,128,256,512,1024,2048])}
          ${number('lr','Шаг обучения',c.lr,.00001,.02,'any')}
          ${number('decay','Штраф за веса',c.decay,0,.3,'any')}
          ${number('clip','Предел нормы градиента',c.clip,.01,100,'any')}
        </div>
      </section>
    </details>
    <details ${c.adapt?'open':''}><summary>Дообучение на монете</summary>${adaptation(c,false)}</details>
    <details><summary>Проверка после обучения</summary>${conditions(test)}</details>`;
}

const checked = key => [...$('fields').querySelectorAll(`[name="${key}"]:checked`)].map(box=>box.value);

function planTraining() {
  const tf=checked('tf').map(Number);
  const networks=checked('architecture');
  $('networkInfo').textContent=networks.length===1 ? state.architectures[networks[0]].description : 'Параметры слоёв заданы в коде архитектур.';
  $('networkOptions').hidden=!networks.some(k=>state.architectures[k].kind==='network');
  control('adaptLr').closest('label').hidden=$('networkOptions').hidden;
  control('name').closest('label').hidden=networks.length>1;
  control('name').required=networks.length===1;
  $('all').checked=networks.length===Object.keys(state.architectures).length;
  $('all').indeterminate=networks.length>0 && !$('all').checked;
  const n=tf.length * networks.length * sets.length;
  const depth=+control('history').value;
  const steps=tf.map(m=>Math.max(m,+control('step').value));
  $('windowInfo').textContent=tf.map((m,i)=>`${m} мин · ${depth/m} свечей · шаг ${steps[i]} мин`).join('   /   ');
  $('plan').textContent=`Серия · ${networks.length} арх. × ${tf.length} интервала × ${sets.length} набора = ${n}`;
}

function setSummary() {
  $('setTabs').innerHTML=sets.map((s,i)=>`<button type="button" aria-pressed="${i===activeSet}" data-set="${i}">${escapeHTML(s.name)} · ${s.features.size}</button>`).join('');
  $('removeSet').hidden=sets.length===1;
  $('cloneSet').disabled=sets.length===3;
}

function displayFeatures() {
  const set=sets[activeSet];
  $('variant').value=set.name;
  setSummary();
  const search=$('search').value.toLowerCase().trim();
  const open=new Set([...$('groups').querySelectorAll('[open]')].map(el=>el.dataset.group));
  const html=[];
  for (const [group,keys] of Object.entries(state.groups)) {
    const matches=keys.filter(k=>[k,state.features[k],state.help[k],group].join(' ').toLowerCase().includes(search));
    if (!matches.length) continue;
    const count=keys.filter(k=>set.features.has(k)).length;
    const expanded=search || open.has(group);
    html.push(`<details data-group="${escapeHTML(group)}" ${expanded?'open':''}>
      <summary>${escapeHTML(group)} <small>${count} / ${keys.length}</small></summary>
      <button type="button" class="link" data-bulk="${count!==keys.length}">${count===keys.length?'Снять выбор группы':'Выбрать всю группу'}</button>
      ${matches.map(k=>`<label class="tick" title="${escapeHTML(state.help[k])}"><input type="checkbox" value="${escapeHTML(k)}" ${set.features.has(k)?'checked':''}>
      <span>${escapeHTML(state.features[k])}<small>${escapeHTML(state.help[k])}</small></span></label>`).join('')}
    </details>`);
  }
  $('groups').innerHTML=html.join('')||'<p>Совпадений нет.</p>';
}

function bindTraining() {
  let auto=true;
  control('name').oninput=()=>{auto=false;};
  $('all').onchange=()=>{
    for (const box of $('networks').querySelectorAll('input')) box.checked=$('all').checked;
    $('networks').dispatchEvent(new Event('change'));
  };
  $('networks').onchange=()=>{
    const names=checked('architecture');
    if (auto && names.length) control('name').value=names[0];
    planTraining();
  };
  for (const box of $('fields').querySelectorAll('[name="tf"]')) box.onchange=planTraining;
  control('history').oninput=control('step').onchange=planTraining;
  function switchTo(i) {
    activeSet=i;
    $('search').value='';
    displayFeatures();
    planTraining();
  }
  $('setTabs').onclick=event=>{
    if (event.target.dataset.set!==undefined) switchTo(+event.target.dataset.set);
  };
  $('cloneSet').onclick=()=>{
    let n=1;
    while (sets.some(s=>s.name==='Вариант '+n)) n++;
    sets.push({name:'Вариант '+n,features:new Set(sets[activeSet].features)});
    switchTo(sets.length-1);
    $('variant').focus(); $('variant').select();
  };
  $('removeSet').onclick=()=>{
    sets.splice(activeSet,1);
    switchTo(Math.max(0,activeSet-1));
  };
  $('variant').oninput=()=>{sets[activeSet].name=$('variant').value;setSummary();};
  $('search').oninput=displayFeatures;
  $('groups').onchange=event=>{
    const box=event.target;
    const {features}=sets[activeSet];
    if (box.checked) features.add(box.value); else features.delete(box.value);
    const group=box.closest('details');
    const keys=state.groups[group.dataset.group];
    const count=keys.filter(k=>features.has(k)).length;
    group.querySelector('summary small').textContent=count+' / '+keys.length;
    const bulk=group.querySelector('button');
    bulk.dataset.bulk=String(count!==keys.length);
    bulk.textContent=count===keys.length?'Снять выбор группы':'Выбрать всю группу';
    setSummary();
  };
  $('groups').onclick=event=>{
    const flag=event.target.dataset.bulk;
    if (flag===undefined) return;
    const {features}=sets[activeSet];
    const group=event.target.closest('details').dataset.group;
    for (const key of state.groups[group]) {
      if (flag==='true') features.add(key); else features.delete(key);
    }
    displayFeatures();
  };
  $('preset').onchange=()=>{
    const i=$('preset').value;
    if (!i) return;
    const keys=i==='all'?Object.keys(state.features):i==='none'?[]:Object.values(state.presets)[i];
    sets[activeSet].features=new Set(keys);
    $('preset').value='';
    displayFeatures();
  };
  switchTo(0);
}


function favoriteCard(saved) {
  const fav=favoriteOf(saved);
  const title=fav?.name || recordName(saved);
  const t=fav?.test;
  return `<h3>${escapeHTML(recordName(saved))} · ${saved.config.timeframe} мин</h3>
    <p>Веса уже сохранены. Звезда запоминает название и текущие условия проверки.</p>
    ${field('name','Название в избранном',title,{type:'text',size:64})}
    ${t?`<h3>Сохранённые условия</h3><dl>${facts([
      ['Рынок',t.symbol||'Все монеты'],['Даты',day(t.start)+' — '+day(t.end)],
      ['Вход / выход',pct(t.entry)+' / '+pct(t.exit)],['Направление',rates[t.side]],
      ['Размер, USDT',(t.sizing==='confidence'?num(t.minimum)+' — ':'')+num(t.amount)],['Позиции',t.slots],
      ['Цель / стоп, б.п.',t.take+' / '+t.stop],['Комиссия / спред / фандинг, б.п.',t.fee+' / '+t.spread+' / '+t.funding]
    ])}</dl><p>${sameTest(t,test)?'Текущие условия совпадают.':'При обновлении будут сохранены текущие условия.'}</p>
    <button id="restore" type="button">Применить ко всем моделям</button>`:''}`;
}

function openEditor(mode,saved) {
  editor=mode;
  source=saved;
  const c={...state.config,...saved?.config};
  const titles={
    conditions:['Условия торговли','Проверить все'],
    train:['Обучение на рынке','Обучить'],
    model:['Модель и данные','Обучить вариант','Дообучить'],
    adapt:['Дообучение на монете','Дообучить'],
    save:['Избранное','Сохранить с условиями']
  };
  if (mode==='save' && favoriteOf(saved)) titles.save=['Избранное','Обновить','Убрать звезду'];
  const [title,action,secondary]=titles[mode];
  $('title').textContent=title;
  $('submit').textContent=action;
  $('plan').hidden=mode!=='train';
  $('secondary').hidden=!secondary;
  $('secondary').textContent=secondary||'';
  $('drawer').dataset.mode=mode;
  $('fields').innerHTML=mode==='conditions'?conditions(test):mode==='train'?training(c):
    mode==='adapt'?adaptation(c,true):mode==='save'?favoriteCard(saved):modelInfo(saved);
  if (mode==='train') {
    bindTraining();
    control('start').min=bounds.first;
    control('start').max=addDays(bounds.last,-15);
    control('end').max=addDays(bounds.last,-2);
  }
  if (mode==='adapt') control('adaptLr').closest('label').hidden=state.architectures[c.architecture].kind==='table';
  if (mode==='save' && $('restore')) {
    $('restore').onclick=()=>{
      test=favoriteOf(saved).test;
      $('drawer').close();
      resetFilters();
      backToMatrix();
      $('base').value=saved.id;
      check();
    };
  }
  if (mode==='model') {
    $('setBase').onclick=()=>{
      $('base').value=saved.id;
      $('drawer').close();
      backToMatrix();
      renderMatrix();
    };
    $('starModel').onclick=()=>openEditor('save',saved);
  }
  if (control('testStart')) {
    for (const key of ['testStart','testEnd']) {
      control(key).min=bounds.first;
      control(key).max=bounds.last;
    }
    const sizing=control('sizing');
    sizing.onchange=()=>{control('minimum').disabled=sizing.value==='fixed';};
    sizing.onchange();
  }
  notify(null,'warning');
  lock(busy);
  if (!$('drawer').open) $('drawer').showModal();
  $('fields').scrollTop=0;
}

function readTest(v,numbers) {
  const t={start:v.testStart,end:v.testEnd,symbol:v.symbol,side:v.side,sizing:v.sizing,
    entry:v.entry/100,exit:v.exit/100,minimum:v.sizing==='fixed'?0:+v.minimum,
    ...numbers('amount slots fee spread funding take stop')};
  if (t.exit>=t.entry) throw new Error('Порог выхода должен быть ниже порога входа.');
  if (t.minimum>t.amount) throw new Error('Минимум превышает номинал позиции.');
  if (t.end<t.start || t.end>addDays(t.start,89)) throw new Error('Укажите от 1 до 90 дней для проверки.');
  return t;
}

function readPlan(v,numbers,t) {
  const architectures=checked('architecture');
  const timeframes=checked('tf').map(Number);
  // Порядок столбцов при повторе совпадает с исходным экспериментом.
  const keys=new Set([...state.config.features,...Object.keys(state.features)]);
  const featureSets=sets.map(s=>({name:s.name.trim(),features:[...keys].filter(k=>s.features.has(k))}));
  if (!architectures.length || !timeframes.length) throw new Error('Выберите архитектуру и интервал свечей.');
  if (featureSets.some(s=>!s.name || !s.features.length)) throw new Error('У каждого набора должны быть название и входы.');
  if (new Set(featureSets.map(s=>s.name)).size!==sets.length) throw new Error('Названия наборов совпадают.');
  if (new Set(featureSets.map(s=>JSON.stringify(s.features))).size!==sets.length) throw new Error('Два набора одинаковы. Измените входы или удалите копию.');
  const config={name:architectures.length>1?architectures[0]:v.name.trim(),architecture:architectures[0],timeframe:timeframes[0],features:featureSets[0].features,
    adapt:v.adapt,start:v.start,end:v.end,optimizer:v.optimizer,
    ...numbers('history step margin epochs batch lr decay seed clip patience minDelta validation calibration adaptDays adaptEpochs adaptLr')};
  if (!config.name) throw new Error('Введите название модели.');
  if (config.end<addDays(config.start,13)) throw new Error('Для обучения нужно минимум 14 дней.');
  if (t.start<addDays(config.end,2)) throw new Error('В разделе проверки укажите начало с отступом в сутки после обучения.');
  return {config,test:t,architectures,timeframes,featureSets};
}

$('form').onsubmit=async event=>{
  event.preventDefault();
  const secondary=event.submitter===$('secondary');
  if (editor==='model') {
    openEditor(secondary?'adapt':'train',source);
    return;
  }
  const v=Object.fromEntries(new FormData(event.target));
  const numbers=keys=>Object.fromEntries(keys.split(' ').map(k=>[k,Number(v[k])]));
  try {
    notify(null);
    if (editor==='save') {
      const name=secondary?'':v.name.trim();
      if (!secondary && !name) throw new Error('Введите название.');
      lock(true);
      const data=await api('favorite',{id:source.id,test,name});
      state.favorites=data.favorites;
      lock(false);
      $('drawer').close();
      renderMatrix();
      return;
    }
    const t=editor==='adapt'?test:readTest(v,numbers);
    if (editor==='conditions') {
      test=t;
      $('drawer').close();
      backToMatrix();
      await check();
      return;
    }
    if (editor==='adapt') {
      if (!v.adapt) throw new Error('Выберите монету для дообучения.');
      lock(true);
      await api('adapt',{id:source.id,symbol:v.adapt,days:+v.adaptDays,epochs:+v.adaptEpochs,lr:+v.adaptLr,test:t});
    } else {
      const plan=readPlan(v,numbers,t);
      lock(true);
      await api('train',plan);
    }
    test=t;
    $('drawer').close();
    resetFilters();
    backToMatrix();
    window.scrollTo(0,0);
    await load();
  } catch (error) {
    lock(false);
    notify(error,$('drawer').open?'warning':'error');
  }
};
$('new').onclick=()=>openEditor('train');
$('configure').onclick=()=>openEditor('conditions');
$('runAll').onclick=()=>{notify(null);check();};
$('cancel').onclick = () => $('drawer').close();
for (const el of document.querySelectorAll('.close')) el.onclick = () => el.closest('dialog').close();
$('stopJob').onclick = async () => {
  $('stopJob').disabled = true;
  try { await api('cancel',{}); }
  catch (error) { notify(error); }
  finally { $('stopJob').disabled=false; }
};
load();
