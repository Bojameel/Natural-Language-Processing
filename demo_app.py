"""Demo web page. Type a message and it shows the predicted intent, the details it found and the response time.

It loads the two saved models (Task 1 intent classifier with context, Task 2 slot model) and serves a single web page
with Python's built-in HTTP server, so no web framework is needed. It never makes a booking: for a predicted booking it
only drafts a confirmation question. Run 202608935_Task1.ipynb and 202608935_Task2.ipynb first so the models exist.

Page options, all off by default so that the default output is the one evaluated below: the "not sure" threshold,
the Task 2 slot model that also reads the assistant turn, the intent without the assistant turn, a random annotated
development turn shown with its gold labels, several messages at once, and a history that can be saved as CSV.
"""
import json
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoTokenizer

from task2_support import TAGS, decode

ROOT = Path(__file__).resolve().parent
INTENT_DIR = ROOT / "outputs" / "task1" / "distilbert_best"
SLOT_DIR = ROOT / "outputs" / "task2" / "BERT_user_best"
SLOT_CONTEXT_DIR = ROOT / "outputs" / "task2" / "BERT_context_best"
OUT = ROOT / "outputs" / "demo"
OUT.mkdir(parents=True, exist_ok=True)
MAX_CHARS = 500
READABLE = {"find_hotel": "find a hotel", "book_hotel": "book a hotel", "find_restaurant": "find a restaurant",
            "book_restaurant": "book a restaurant table"}


def threshold():
    """Confidence threshold chosen on development data by evaluate(); 0.9 until that has run."""
    f = OUT / "demo_evaluation.json"
    return json.loads(f.read_text(encoding="utf-8"))["threshold"] if f.exists() else 0.9


class Assistant:
    def __init__(self, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tok = AutoTokenizer.from_pretrained(INTENT_DIR)
        self.intent = AutoModelForSequenceClassification.from_pretrained(INTENT_DIR).to(self.device).eval()
        self.slot_models = {"user": self._load_slots(SLOT_DIR)}
        self.labels = [self.intent.config.id2label[i] for i in range(self.intent.config.num_labels)]
        self.threshold = threshold()
        self.lock = threading.Lock()
        self._dev = None
        self.predict("Warm-up request.")  # the first GPU call is slow; do it before any user waits for it

    def _load_slots(self, folder):
        return AutoTokenizer.from_pretrained(folder), AutoModelForTokenClassification.from_pretrained(folder).to(self.device).eval()

    def _slot_model(self, name):
        """The customer-only model is loaded at start; the context model only when it is first asked for."""
        if name not in self.slot_models:
            self.slot_models[name] = self._load_slots(SLOT_CONTEXT_DIR)
        return self.slot_models[name]

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def _intent_probs(self, user, system):
        """Assistant + customer turn as in Task 1: the customer turn is kept whole, oldest assistant pieces go first."""
        u = self.tok(user, add_special_tokens=False)["input_ids"][:125]
        s = self.tok(system, add_special_tokens=False)["input_ids"] if system else []
        budget = 125 - len(u)
        ids = self.tok.build_inputs_with_special_tokens(s[-budget:] if budget else [], u)
        return torch.softmax(self.intent(input_ids=torch.tensor([ids], device=self.device)).logits[0], -1).cpu().numpy()

    def _slot_spans(self, user, system, name):
        """Customer-only model: [CLS] customer [SEP]. Context model: [CLS] assistant [SEP] customer [SEP], as in Task 2."""
        tok, net = self._slot_model(name)
        enc = tok(user, add_special_tokens=False, return_offsets_mapping=True)
        pieces, offsets = enc["input_ids"][:125], enc["offset_mapping"][:125]
        if name == "context":
            s = tok(system, add_special_tokens=False)["input_ids"] if system else []
            budget = 125 - len(pieces)
            s = s[-budget:] if budget else []
            ids, first = tok.build_inputs_with_special_tokens(s, pieces), len(s) + 2
        else:
            ids, first = tok.build_inputs_with_special_tokens(pieces), 1
        tags = net(input_ids=torch.tensor([ids], device=self.device)).logits[0].argmax(-1).cpu().tolist()
        return decode(offsets, [TAGS[t] for t in tags[first:first + len(pieces)]])[0]

    @torch.inference_mode()
    def predict(self, user, system="", threshold=None, slot_model="user", compare=False):
        """Same input format as the notebooks. With the default arguments this is the evaluated demo behaviour."""
        user, system = (user or "").strip(), (system or "").strip()
        if not user:
            return {"error": "Please type a customer message."}
        cut = threshold if threshold is not None else self.threshold
        slot_model = "context" if slot_model == "context" and SLOT_CONTEXT_DIR.exists() else "user"
        note = ""
        if len(user) > MAX_CHARS:
            user, note = user[:MAX_CHARS], f"Only the first {MAX_CHARS} characters were used."
        with self.lock:
            self._slot_model(slot_model)  # load before the timing starts
            self._sync(); t0 = time.perf_counter()
            probs = self._intent_probs(user, system)
            self._sync(); t1 = time.perf_counter()
            spans = self._slot_spans(user, system, slot_model)
            self._sync(); t2 = time.perf_counter()
            alone = self._intent_probs(user, "") if compare else None
        intent = self.labels[int(probs.argmax())]
        confident = bool(probs.max() >= cut)
        slots = [dict(start=a, end=b, type=t, text=user[a:b]) for a, b, t in spans]
        details = ", ".join(f"{x['type'].split('-')[1]}: {x['text']}" for x in slots)
        if not confident:
            reply = "I am not sure what you would like to do. Do you want to search for or book a hotel or a restaurant?"
        elif intent.startswith("book"):
            reply = f"Before I {READABLE[intent]}, please confirm" + (f" these details: {details}." if details else " the details.")
        else:
            reply = f"I will search for {READABLE[intent].split(' ', 1)[1]}" + (f" ({details})." if details else ".")
        result = {"customer": user, "assistant": system, "intent": intent, "readable_intent": READABLE[intent],
                  "probabilities": {l: round(float(p), 4) for l, p in zip(self.labels, probs)}, "confident": confident,
                  "threshold": cut, "slots": slots, "reply": reply, "note": note, "slot_model": slot_model,
                  "ms": {"intent": round(1000 * (t1 - t0), 1), "slots": round(1000 * (t2 - t1), 1),
                         "total": round(1000 * (t2 - t0), 1)}, "device": str(self.device)}
        if alone is not None:
            result["without_assistant"] = {"intent": self.labels[int(alone.argmax())],
                                           "probabilities": {l: round(float(p), 4) for l, p in zip(self.labels, alone)}}
        return result

    def dev_turns(self):
        """Annotated development turns (text from Task 1's turn table, spans from Task 2's manifest); [] if missing."""
        if self._dev is None:
            import pandas as pd
            turns, spans = ROOT / "outputs" / "task1" / "turns.csv.gz", ROOT / "outputs" / "task2" / "split_manifest.csv"
            if not (turns.exists() and spans.exists()):
                self._dev = []
            else:
                key = ["split", "dialogue_id", "turn_id"]
                t = pd.read_csv(turns, dtype={"turn_id": str}).query("split == 'dev'")
                s = pd.read_csv(spans, dtype={"turn_id": str}).query("split == 'dev'")
                d = t.merge(s, on=key).fillna({"system": ""})
                self._dev = d[key + ["user", "system", "gold", "spans"]].to_dict("records")
        return self._dev

    def sample(self):
        """A random annotated development turn with its gold intent and spans."""
        rows = self.dev_turns()
        if not rows:
            return {"error": "The annotated turns are not available. Run 202608935_Task1.ipynb and 202608935_Task2.ipynb first."}
        r = random.choice(rows)
        return {"user": r["user"], "system": r["system"], "intent": r["gold"], "readable_intent": READABLE[r["gold"]],
                "spans": [dict(start=a, end=b, type=t, text=r["user"][a:b]) for a, b, t in json.loads(r["spans"])],
                "id": f"{r['dialogue_id']} turn {r['turn_id']}"}

    def info(self):
        f = OUT / "demo_evaluation.json"
        ev = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        return {"threshold": self.threshold, "device": str(self.device), "gpu": ev.get("gpu"),
                "context_slots": SLOT_CONTEXT_DIR.exists(), "at_threshold": ev.get("at_threshold"),
                "ms_median": ev.get("ms_median"), "dev_turns": ev.get("dev_turns")}


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hotel and restaurant assistant</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
:root{color-scheme:light dark;--bg:light-dark(#fff,#101418);--ink:light-dark(#101418,#eef1f4);--slate:light-dark(#55606e,#9aa6b2);
--line:light-dark(#e2e5e9,#2a3038);--panel:light-dark(#f4f5f7,#181d23);--acc:#ffd84a;--accink:#101418;
--hn:light-dark(#c8eed5,#1f4b33);--rn:light-dark(#e0d8ff,#3b3266);--rf:light-dark(#ffd2de,#5b2335);--rt:light-dark(#cde4ff,#1c3c5d);
--ok:light-dark(#17703f,#6fd39a);--bad:light-dark(#b3261e,#ff8a80)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
html,body{margin:0}
body{background:var(--bg);color:var(--ink);font:16px/1.55 Manrope,"Segoe UI",system-ui,sans-serif;overflow-x:clip}
.band{padding-block:clamp(24px,3.5vw,48px);padding-inline:max(5vw,16px)}
.wrap{max-width:1240px;margin:0 auto}
header{border-bottom:1px solid var(--line)}
h1{font-size:clamp(32px,4.4vw,48px);line-height:1.05;margin:0 0 10px;font-weight:800;letter-spacing:-.02em}
header p{margin:0;color:var(--slate);max-width:68ch;font-size:17px}
h2{font-size:22px;margin:0 0 6px;font-weight:800}
.grid{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,7fr);gap:clamp(24px,4vw,56px);align-items:start}
@media(max-width:900px){.grid{grid-template-columns:minmax(0,1fr)}}
label,legend{display:block;font-weight:700;margin:18px 0 6px}
label small,legend small{font-weight:500;color:var(--slate)}
textarea{width:100%;font:16px/1.5 Manrope,"Segoe UI",system-ui,sans-serif;color:var(--ink);background:var(--bg);border:1.5px solid var(--line);border-radius:10px;padding:10px 12px;resize:vertical}
textarea:focus,button:focus-visible,input:focus-visible{outline:3px solid var(--acc);outline-offset:2px}
textarea:focus{border-color:var(--ink)}
button{font:inherit;font-weight:700;min-height:44px;padding:0 18px;border-radius:10px;border:1.5px solid var(--line);background:var(--bg);color:var(--ink);cursor:pointer}
button:hover{border-color:var(--ink)}button:disabled{opacity:.5;cursor:wait}
.primary{background:var(--ink);color:var(--bg);border-color:var(--ink)}
.row{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-top:14px}
.hint{color:var(--slate);font-size:13px}
.chips{display:flex;flex-wrap:wrap;gap:8px}
.chips button{min-height:40px;font-weight:600;font-size:14px;padding:0 14px;border-radius:999px;background:var(--panel);border-color:transparent}
.chips button:hover{border-color:var(--ink)}
fieldset{border:0;margin:0;padding:0}
.seg{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);border:1.5px solid var(--line);border-radius:10px;overflow:hidden}
.seg label{margin:0;font-weight:600;font-size:14px;display:flex;align-items:center;justify-content:center;text-align:center;min-height:44px;padding:6px 10px;cursor:pointer;position:relative}
.seg input{position:absolute;opacity:0;pointer-events:none}
.seg label:has(input:checked){background:var(--ink);color:var(--bg)}
.seg label:has(input:focus-visible){outline:3px solid var(--acc);outline-offset:-3px}
.seg label:has(input:disabled){opacity:.45;cursor:not-allowed}
input[type=range]{width:100%;accent-color:var(--ink);height:32px;margin:0}
.check{display:flex;gap:10px;align-items:center;font-weight:600;min-height:44px;margin-top:10px;cursor:pointer}
.check input{width:20px;height:20px;accent-color:var(--ink);flex:none}
.link{border:0;padding:0;min-height:32px;background:none;color:var(--slate);text-decoration:underline;font-weight:500;font-size:14px}
.opts{border-top:1px solid var(--line);margin-top:26px;padding-top:4px}
.fig small,.blk small{display:block;color:var(--slate);font-size:14px;font-weight:600}
.fig strong{display:inline-block;font-size:clamp(30px,4vw,44px);line-height:1.1;font-weight:800;letter-spacing:-.02em;margin:6px 0}
.slab{background:var(--acc);color:var(--accink);padding:4px 14px;border-radius:8px}
.unsure{color:var(--slate)}
.fig p{margin:4px 0 0;color:var(--slate)}
.conv{display:grid;gap:10px;margin:22px 0}
.b{max-width:88%;padding:10px 14px;border-radius:14px;background:var(--panel);font-size:17px;line-height:1.9}
.b small{display:block;font-size:13px;line-height:1.4;color:var(--slate);font-weight:600}
.b.cus{justify-self:end;background:var(--bg);border:1.5px solid var(--ink);border-bottom-right-radius:4px}
.b.sys,.b.rep{justify-self:start;border-bottom-left-radius:4px}
.b.rep{border:1.5px dashed var(--slate);background:var(--bg)}
mark{color:var(--ink);padding:2px 5px;border-radius:5px;box-decoration-break:clone;-webkit-box-decoration-break:clone}
mark i{font-style:normal;font-size:11px;font-weight:700;margin-left:4px;opacity:.75;white-space:nowrap}
.hotel-name{background:var(--hn)}.restaurant-name{background:var(--rn)}.restaurant-food{background:var(--rf)}.restaurant-booktime{background:var(--rt)}
.blk{border-top:1px solid var(--line);padding-top:16px;margin-top:20px}
.marks{margin-top:6px;line-height:2.1}
.bars{display:grid;gap:8px;margin-top:10px}
.bar{display:grid;grid-template-columns:minmax(0,11em) minmax(0,1fr) 4.2em;gap:10px;align-items:center;font-size:14px}
.track{position:relative;height:14px;background:var(--panel);border-radius:4px}
.fill{height:100%;border-radius:4px;background:var(--slate);opacity:.5}
.bar.top .fill{background:var(--ink);opacity:1}.bar.top{font-weight:700}
.cut{position:absolute;top:-4px;bottom:-4px;width:3px;margin-left:-1px;background:var(--acc);border-radius:2px}
.num{text-align:right;font-variant-numeric:tabular-nums}
.two{display:grid;grid-template-columns:minmax(0,1fr);gap:18px}
@media(max-width:600px){.bar{grid-template-columns:minmax(0,8.5em) minmax(0,1fr) 3.8em}}
.ok{color:var(--ok);font-weight:700}.bad{color:var(--bad);font-weight:700}
.time{display:flex;flex-wrap:wrap;align-items:baseline;gap:6px 22px;color:var(--slate);font-size:14px}
.time b{color:var(--ink);font-size:24px;font-weight:800;font-variant-numeric:tabular-nums}
.empty{color:var(--slate)}
.sec{border-top:1px solid var(--line)}
.sec .intro{color:var(--slate);margin:0 0 4px;max-width:70ch}
.scroll{overflow-x:auto;margin-top:12px}
table{width:100%;border-collapse:collapse;font-size:14px}
th,td{text-align:left;padding:9px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--slate);font-weight:600}
td.n{font-variant-numeric:tabular-nums;white-space:nowrap}
footer{background:var(--panel);color:var(--slate);font-size:14px}
footer p{max-width:80ch;margin:20px 0 0}
.facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,200px),1fr));gap:18px}
.facts strong{display:block;color:var(--ink);font-size:28px;font-weight:800;line-height:1.2}
@media(max-width:600px){table{font-size:13px}.stack thead{display:none}.stack tr{display:grid;padding-block:10px;border-bottom:1px solid var(--line)}.stack td{display:flow-root;border:0;padding:3px 0;padding-inline-start:8em;text-align:start}.stack td::before{content:attr(data-l);float:inline-start;width:7.5em;margin-inline-start:-8em;white-space:normal;color:var(--slate)}.stack td:empty{display:none}}
@media(prefers-reduced-motion:no-preference){.fill{transition:width .3s}}
</style>
<script>new MutationObserver(()=>{for(const c of document.querySelectorAll('.stack td:not([data-l])')){let i=0,p=c;while(p=p.previousElementSibling)i+=p.colSpan;c.dataset.l=c.closest('table').rows[0].cells[i]?.textContent||''}}).observe(document,{childList:true,subtree:true})</script>
</head><body>
<header class="band"><div class="wrap">
<h1>Hotel and restaurant assistant</h1>
<p>Type what a customer says. The page shows what they want, the details it found and how the assistant would answer.
Nothing is booked.</p></div></header>

<main class="band"><div class="wrap grid">
<section aria-label="Message and options">
<label for="sys">Assistant's previous message <small>(optional)</small></label>
<textarea id="sys" rows="2" placeholder="Would you like me to book it?"></textarea>
<label for="usr">Customer message</label>
<textarea id="usr" rows="3" placeholder="Book an Italian restaurant at 7 pm."></textarea>
<div class="row"><button id="go" class="primary">Analyse</button><button id="real">Real conversation turn</button>
<span class="hint">Ctrl + Enter also analyses</span></div>
<label>Examples</label><div class="chips" id="ex"></div>
<div class="opts">
<fieldset><legend>Details model <small>(Task 2)</small></legend>
<div class="seg"><label><input type="radio" name="sm" id="sm-user" value="user" checked>Customer message only</label>
<label><input type="radio" name="sm" id="sm-context" value="context">Also reads the assistant</label></div></fieldset>
<label for="thr">Say "not sure" below confidence <output id="thrv" for="thr"></output></label>
<input type="range" id="thr" min="0.5" max="0.95" step="0.05" value="0.7">
<button class="link" id="thrreset">Reset</button>
<label class="check" for="cmp"><input type="checkbox" id="cmp">Also predict the intent without the assistant's message</label>
</div>
</section>
<section id="out" aria-live="polite"><p class="empty">Loading…</p></section>
</div></main>

<section class="band sec"><div class="wrap">
<h2>Many messages at once</h2>
<p class="intro">Each line is analysed as a separate customer message, without an assistant message.</p>
<label for="batch">Customer messages <small>(one per line, up to 30)</small></label>
<textarea id="batch" rows="4">I want a cheap hotel in the east.
Can I book a table for four at 19:30?
Is there a Chinese place in the centre?
Please book the Lensfield Hotel for 3 nights.</textarea>
<div class="row"><button id="runbatch" class="primary">Analyse all</button><span class="hint" id="bstat"></span></div>
<div class="scroll"><table class="stack" id="btab"></table></div>
</div></section>

<section class="band sec"><div class="wrap">
<h2>History</h2>
<p class="intro">Every message analysed above, newest first. It is kept in this browser only.</p>
<div class="row"><button id="csv">Download CSV</button><button id="clear">Clear history</button></div>
<div class="scroll"><table class="stack" id="htab"></table></div>
</div></section>

<footer class="band"><div class="wrap">
<div class="facts" id="facts"></div>
<p>Intent: DistilBERT from Task 1, reading the assistant's previous message and the customer message. Details: DistilBERT
from Task 2 (hotel name, restaurant name, food type, booking time). The figures above were measured on the MultiWOZ 2.2
development split; real conversation turns come from the same split, with their annotated labels.</p>
</div></footer>

<script>
{
const $=id=>document.getElementById(id);
const theme=new URLSearchParams(location.search).get('theme');if(theme==='light'||theme==='dark')document.documentElement.dataset.theme=theme;
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const READ={find_hotel:'find a hotel',book_hotel:'book a hotel',find_restaurant:'find a restaurant',book_restaurant:'book a restaurant table'};
const TYPE={'hotel-name':'hotel name','restaurant-name':'restaurant name','restaurant-food':'food type','restaurant-booktime':'booking time'};
const EX=[
 {n:'Proposal example',s:'',u:'Book an Italian restaurant at 7 pm.'},
 {n:'Booking reply',s:'I have 3 options. Would you like me to book one?',u:'Yes please, the Acorn Guest House for 2 nights.'},
 {n:'Short reply',s:'Shall I reserve a table for you?',u:'Yes, please.'},
 {n:'Hotel search',s:'',u:'I am looking for a cheap guest house in the north with free parking.'},
 {n:'Restaurant by name',s:'',u:'What is the phone number of Pizza Hut City Centre?'},
 {n:'Other service',s:'',u:'I need a taxi to the train station.'}];
const store={get:(k,d)=>{try{return JSON.parse(localStorage.getItem(k))??d}catch(e){return d}},set:(k,v)=>{try{localStorage.setItem(k,JSON.stringify(v))}catch(e){}}};
let info={threshold:0.7},gold=null,last=null,hist=store.get('demo-history',[]);

const top=p=>Math.max(...Object.values(p));
const mk=s=>`<mark class="${esc(s.type)}">${esc(s.text)}<i>${esc(TYPE[s.type]||s.type)}</i></mark>`;
function highlight(text,slots){let h='',i=0;for(const s of [...slots].sort((a,b)=>a.start-b.start)){h+=esc(text.slice(i,s.start))+mk(s);i=s.end}return h+esc(text.slice(i))}
function bars(p,cut){const best=Object.keys(p).reduce((a,b)=>p[a]>=p[b]?a:b);
 return '<div class="bars">'+Object.entries(p).map(([k,v])=>`<div class="bar${k===best?' top':''}"><span>${esc(READ[k]||k)}</span><div class="track"><div class="fill" style="width:${(v*100).toFixed(1)}%"></div><div class="cut" style="left:${cut*100}%"></div></div><span class="num">${(v*100).toFixed(1)}%</span></div>`).join('')+'</div>'}
const spanKey=s=>JSON.stringify(s.map(x=>[x.start,x.end,x.type]).sort());
const details=r=>r.slots.map(s=>TYPE[s.type]+': '+s.text).join('; ');

function opts(){return{threshold:+$('thr').value,slot_model:document.querySelector('input[name=sm]:checked').value,compare:$('cmp').checked}}
function saveInputs(){store.set('demo-inputs',{sys:$('sys').value,usr:$('usr').value,...opts()})}
function showThr(){$('thrv').textContent=(+$('thr').value).toFixed(2)}

function render(r){
 if(r.error){$('out').innerHTML=`<p class="empty">${esc(r.error)}</p>`;return}
 const c=top(r.probabilities);
 let h='<div class="fig"><small>What the customer wants</small>'+(r.confident?`<strong class="slab">${esc(r.readable_intent)}</strong>`:'<strong class="unsure">Not sure</strong>')+
  `<p>Confidence ${(c*100).toFixed(1)}%, ${r.confident?'above':'below'} the threshold of ${r.threshold.toFixed(2)}`+(r.confident?'':`. Top guess: ${esc(r.readable_intent)}`)+'</p></div>';
 h+='<div class="conv">'+(r.assistant?`<div class="b sys"><small>Assistant</small>${esc(r.assistant)}</div>`:'')+
  `<div class="b cus"><small>Customer</small>${highlight(r.customer,r.slots)}</div><div class="b rep"><small>Assistant would reply</small>${esc(r.reply)}</div></div>`;
 if(r.note)h+=`<p class="hint">${esc(r.note)}</p>`;
 h+=`<div class="blk"><small>Details found by the ${r.slot_model==='context'?'model that also reads the assistant':'customer-message model'}</small><div class="marks">${r.slots.length?r.slots.map(mk).join(' '):'<span class="empty">No hotel name, restaurant name, food type or booking time.</span>'}</div></div>`;
 if(r.without_assistant){const w=r.without_assistant,same=w.intent===r.intent;
  h+=`<div class="blk two"><div><small>With the assistant's message</small>${bars(r.probabilities,r.threshold)}</div><div><small>Without it: ${esc(READ[w.intent])} <span class="${same?'ok':'bad'}">${same?'same':'changes'}</span></small>${bars(w.probabilities,r.threshold)}</div></div>`}
 else h+=`<div class="blk"><small>All four intents (yellow line: threshold)</small>${bars(r.probabilities,r.threshold)}</div>`;
 if(gold){const iOk=gold.intent===r.intent,sOk=spanKey(gold.spans)===spanKey(r.slots);
  h+=`<div class="blk"><small>Annotated in MultiWOZ 2.2, ${esc(gold.id)}</small><p style="margin:6px 0;line-height:2.1">Intent: <b>${esc(gold.readable_intent)}</b> <span class="${iOk?'ok':'bad'}">${iOk?'matches':'differs'}</span><br>Details: ${gold.spans.length?gold.spans.map(mk).join(' '):'none'} <span class="${sOk?'ok':'bad'}">${sOk?'match':'differ'}</span></p></div>`}
 h+=`<div class="blk time"><span><b>${r.ms.total}</b> ms in total</span><span>intent ${r.ms.intent} ms</span><span>details ${r.ms.slots} ms</span><span>on ${esc(r.device==='cuda'?(info.gpu||'GPU'):'CPU')}</span></div>`;
 $('out').innerHTML=h}

async function post(body){return (await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})).json()}
async function run(){
 const body={user:$('usr').value,system:$('sys').value,...opts()};saveInputs();
 if(gold&&(gold.user!==body.user.trim()||gold.system!==body.system.trim()))gold=null;
 $('go').disabled=true;
 try{const r=await post(body);last=r;render(r);if(!r.error)addHist(r)}
 catch(e){$('out').innerHTML='<p class="empty">The app is not responding. Check that the PowerShell window running it is still open.</p>'}
 $('go').disabled=false}
const rerun=()=>{if(last&&!last.error)run()};

function addHist(r){hist.unshift({time:new Date().toLocaleString(),assistant:r.assistant,customer:r.customer,intent:r.confident?r.readable_intent:'not sure ('+r.readable_intent+')',
 confidence:top(r.probabilities).toFixed(3),threshold:r.threshold,details:details(r),ms:r.ms.total,details_model:r.slot_model});
 hist=hist.slice(0,200);store.set('demo-history',hist);drawHist()}
function drawHist(){$('htab').innerHTML=hist.length?'<thead><tr><th>Time</th><th>Customer message</th><th>Intent</th><th>Confidence</th><th>Details</th><th>ms</th></tr></thead><tbody>'+
 hist.slice(0,50).map(x=>`<tr><td class="n">${esc(x.time)}</td><td>${esc(x.customer)}</td><td>${esc(x.intent)}</td><td class="n">${esc(x.confidence)}</td><td>${esc(x.details)||'none'}</td><td class="n">${esc(x.ms)}</td></tr>`).join('')+'</tbody>':
 '<tbody><tr><td class="empty">Nothing analysed yet.</td></tr></tbody>'}

$('ex').innerHTML=EX.map((e,i)=>`<button data-i="${i}">${esc(e.n)}</button>`).join('');
$('ex').onclick=ev=>{const b=ev.target.closest('button');if(!b)return;const e=EX[b.dataset.i];$('sys').value=e.s;$('usr').value=e.u;gold=null;run()};
$('go').onclick=run;
for(const id of ['sys','usr'])$(id).addEventListener('keydown',e=>{if(e.key==='Enter'&&(e.ctrlKey||e.metaKey)){e.preventDefault();run()}});
$('real').onclick=async()=>{const g=await (await fetch('/api/sample')).json();
 if(g.error){$('out').innerHTML=`<p class="empty">${esc(g.error)}</p>`;return}
 $('sys').value=g.system;$('usr').value=g.user;g.user=g.user.trim();g.system=g.system.trim();gold=g;run()};
$('thr').oninput=()=>{showThr();saveInputs()};$('thr').onchange=rerun;
$('thrreset').onclick=()=>{$('thr').value=info.threshold;showThr();rerun()};
document.querySelectorAll('input[name=sm]').forEach(x=>x.onchange=rerun);$('cmp').onchange=rerun;
$('csv').onclick=()=>{const cols=['time','assistant','customer','intent','confidence','threshold','details','ms','details_model'],q=v=>'"'+String(v??'').replace(/"/g,'""')+'"';
 const url=URL.createObjectURL(new Blob(['﻿'+[cols.join(','),...hist.map(x=>cols.map(c=>q(x[c])).join(','))].join('\r\n')],{type:'text/csv'}));
 const a=document.createElement('a');a.href=url;a.download='demo_history.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};
$('clear').onclick=()=>{hist=[];store.set('demo-history',hist);drawHist()};
$('runbatch').onclick=async()=>{const lines=$('batch').value.split('\n').map(s=>s.trim()).filter(Boolean).slice(0,30);
 if(!lines.length)return;$('runbatch').disabled=true;const rows=[];
 for(const [i,u] of lines.entries()){$('bstat').textContent=`${i+1} of ${lines.length}`;rows.push(await post({user:u,system:'',...opts(),compare:false}))}
 $('bstat').textContent=`${rows.length} analysed`;$('runbatch').disabled=false;
 $('btab').innerHTML='<thead><tr><th>Customer message</th><th>Intent</th><th>Confidence</th><th>Details</th><th>ms</th></tr></thead><tbody>'+
  rows.map(r=>`<tr><td>${highlight(r.customer,r.slots)}</td><td>${r.confident?esc(r.readable_intent):'not sure'}</td><td class="n">${(top(r.probabilities)*100).toFixed(1)}%</td><td>${esc(details(r))||'none'}</td><td class="n">${r.ms.total}</td></tr>`).join('')+'</tbody>'};

(async()=>{
 try{info=await (await fetch('/api/info')).json()}catch(e){}
 $('thrreset').textContent=`Reset to ${info.threshold.toFixed(2)}, the value chosen on development data`;
 if(!info.context_slots)$('sm-context').disabled=true;
 const a=info.at_threshold;
 if(a)$('facts').innerHTML=[[`${(a.in_scope_answered*100).toFixed(1)}%`,`of hotel and restaurant turns answered at ${info.threshold.toFixed(2)}`],
  [`${(a.accuracy_answered*100).toFixed(1)}%`,'of those answers correct'],[`${(a.other_service_flagged*100).toFixed(1)}%`,'of taxi, train and other-service turns marked not sure'],
  [`${(+info.ms_median).toFixed(1)} ms`,'median response time']].map(([v,t])=>`<div><strong>${esc(v)}</strong>${esc(t)}</div>`).join('');
 const saved=store.get('demo-inputs',null),q=new URLSearchParams(location.search);
 $('thr').value=saved?.threshold??info.threshold;
 if(saved?.slot_model==='context'&&info.context_slots)$('sm-context').checked=true;
 $('cmp').checked=!!saved?.compare;
 if(q.has('user')){$('usr').value=q.get('user');$('sys').value=q.get('system')||'';$('thr').value=info.threshold;$('sm-user').checked=true;$('cmp').checked=q.get('compare')==='1'}
 else if(saved?.usr){$('usr').value=saved.usr;$('sys').value=saved.sys||''}
 else{$('usr').value=EX[0].u;$('sys').value=EX[0].s}
 showThr();drawHist();run()})();
}
</script></body></html>"""


def make_handler(assistant):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, kind):
            data = body.encode("utf-8")
            self.send_response(code); self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

        def _json(self, result):
            self._send(200, json.dumps(result, ensure_ascii=False), "application/json")

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                self._send(200, PAGE, "text/html; charset=utf-8")
            elif path == "/api/info":
                self._json(assistant.info())
            elif path == "/api/sample":
                self._json(assistant.sample())
            else:
                self._send(404, "Not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/predict":
                return self._send(404, "Not found", "text/plain")
            try:
                length = min(int(self.headers.get("Content-Length", 0)), 20000)
                req = json.loads(self.rfile.read(length) or b"{}")
                cut = req.get("threshold")
                cut = min(max(float(cut), 0.0), 1.0) if cut is not None else None
                result = assistant.predict(str(req.get("user", "")), str(req.get("system", "")), threshold=cut,
                                           slot_model=str(req.get("slot_model", "user")), compare=bool(req.get("compare")))
            except (ValueError, TypeError):
                result = {"error": "The request could not be read."}
            self._json(result)

        def log_message(self, *args):
            pass
    return Handler


def serve(assistant, port=7860, background=True):
    """Start the web server on this computer only (127.0.0.1)."""
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(assistant))
    if background:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server
    server.serve_forever()


# evaluation on development data

def other_service_turns(split="dev"):
    """Customer turns with one active intent outside the four classes (taxi, train, attraction, ...)."""
    from task2_support import DATA, INTENTS
    rows = []
    for f in sorted((DATA / split).glob("dialogues_*.json")):
        for d in json.loads(f.read_text(encoding="utf-8")):
            for i, t in enumerate(d["turns"]):
                if t["speaker"] != "USER":
                    continue
                active = {fr.get("state", {}).get("active_intent") for fr in t["frames"]} - {None, "", "NONE"}
                if len(active) == 1 and next(iter(active)) not in INTENTS:
                    prev = d["turns"][i - 1] if i else {}
                    rows.append(dict(user=t["utterance"], system=prev.get("utterance", "") if prev.get("speaker") == "SYSTEM" else "",
                                     intent=next(iter(active))))
    import pandas as pd
    return pd.DataFrame(rows)


def evaluate(app, cpu_requests=100, seed=42):
    """Single-request predictions for every development turn: agreement with the notebooks' saved predictions,
    response time, and a confidence threshold chosen on development data (in-scope and other-service turns)."""
    import pandas as pd
    from task2_support import KEY, load_turns
    dev = load_turns().query("split == 'dev'").reset_index(drop=True)
    for k in range(5):  # warm-up, not timed
        app.predict(dev.user[k], dev.system[k])
    res = [app.predict(u, s) for u, s in zip(dev.user, dev.system)]
    intents = np.array([r["intent"] for r in res]); conf = np.array([max(r["probabilities"].values()) for r in res])
    saved_i = pd.read_csv(ROOT / "outputs" / "task1" / "pred_DistilBERT_dev.csv", dtype={"turn_id": str})
    saved_i = dev[KEY].merge(saved_i, on=KEY, how="left").prediction.to_numpy()
    saved_s = pd.read_csv(ROOT / "outputs" / "task2" / "pred_BERT_user_dev.csv", dtype={"turn_id": str})
    saved_s = [sorted(tuple(x) for x in json.loads(v)) for v in dev[KEY].merge(saved_s, on=KEY, how="left").prediction]
    app_s = [sorted((x["start"], x["end"], x["type"]) for x in r["slots"]) for r in res]
    ms = np.array([r["ms"]["total"] for r in res])

    other = other_service_turns("dev")
    other = other.sample(n=min(500, len(other)), random_state=seed).reset_index(drop=True)
    other_conf = np.array([max(app.predict(u, s)["probabilities"].values()) for u, s in zip(other.user, other.system)])
    correct = intents == dev.intent.to_numpy()
    table = []
    for t in np.round(np.arange(0.5, 1.0, 0.05), 2):
        keep = conf >= t
        table.append(dict(threshold=float(t), in_scope_answered=float(keep.mean()),
                          accuracy_answered=float(correct[keep].mean()) if keep.any() else float("nan"),
                          accuracy_not_answered=float(correct[~keep].mean()) if (~keep).any() else float("nan"),
                          other_service_flagged=float((other_conf < t).mean())))
    table = pd.DataFrame(table)
    table.to_csv(OUT / "threshold_table.csv", index=False)
    # rule fixed before looking at the table: the highest threshold that still answers at least 95% of in-scope turns
    chosen = float(table[table.in_scope_answered >= 0.95].threshold.max())

    cpu = None
    if app.device.type == "cuda" and cpu_requests:
        slow = Assistant("cpu")
        sample = dev.sample(n=cpu_requests, random_state=seed)
        slow.predict(sample.user.iloc[0], sample.system.iloc[0])
        cpu = [slow.predict(u, s)["ms"]["total"] for u, s in zip(sample.user, sample.system)]
        del slow
    result = dict(
        dev_turns=len(dev), intent_agreement_with_notebook=float((intents == saved_i).mean()),
        slot_agreement_with_notebook=float(np.mean([a == b for a, b in zip(app_s, saved_s)])),
        intent_accuracy=float(correct.mean()), device=str(app.device),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        ms_median=float(np.median(ms)), ms_p95=float(np.percentile(ms, 95)), ms_max=float(ms.max()),
        cpu_requests=cpu_requests if cpu else 0, cpu_ms_median=float(np.median(cpu)) if cpu else None,
        cpu_ms_p95=float(np.percentile(cpu, 95)) if cpu else None,
        other_service_turns=len(other), other_service_intents=other.intent.value_counts().to_dict(),
        threshold=chosen, threshold_rule="highest threshold (0.50-0.95, step 0.05) answering at least 95% of in-scope dev turns",
        at_threshold=table[table.threshold == chosen].iloc[0].to_dict())
    (OUT / "demo_evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    app.threshold = chosen
    return result, table


if __name__ == "__main__":
    app = Assistant()
    print("Open http://127.0.0.1:7860 (Ctrl+C to stop)", flush=True)
    serve(app, background=False)
