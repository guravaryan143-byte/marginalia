"""HAVEN-inspired visual system: dark atmosphere, one floating frosted-glass window, mint/teal accents."""

import streamlit as st

CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700&display=swap');

:root{
  --mint:#7ee8d0; --teal:#3cc4b4; --lime:#e3fbb0;
  --grad:linear-gradient(135deg,#e3fbb0 0%,#8ef0d6 45%,#3cc4b4 100%);
  --glass:rgba(86,90,82,.38); --card:rgba(255,255,255,.075); --card-hover:rgba(255,255,255,.12);
  --line:rgba(255,255,255,.14); --line-strong:rgba(255,255,255,.22);
  --text:#fff; --muted:rgba(255,255,255,.62); --coral:#ffb3a3; --amber:#f2dc9b;
  --out:cubic-bezier(.16,1,.3,1); --ease:cubic-bezier(.65,0,.35,1); --spring:cubic-bezier(.34,1.56,.64,1);
  --sx:0; --sy:0;
}

/* ---------- base ---------- */
html, body, .stApp, [data-testid="stMarkdownContainer"], p, h1, h2, h3, h4, label, input, textarea, button, li, td, th{
  font-family:'Manrope', system-ui, sans-serif;
}
.stApp{
  color:var(--text);
  background:
    radial-gradient(1100px 640px at 8% -8%, rgba(126,232,208,.17), transparent 62%),
    radial-gradient(900px 560px at 100% 105%, rgba(227,251,176,.09), transparent 58%),
    radial-gradient(ellipse at 50% 40%, transparent 52%, rgba(0,0,0,.6) 100%),
    #0a0d0c;
  background-attachment:fixed;
}
[data-testid="stHeader"]{background:transparent; height:0; min-height:0}
[data-testid="stToolbar"], [data-testid="stDecoration"], footer, #MainMenu{display:none !important}
[data-testid="stAppViewContainer"]{overflow-x:hidden}
[data-testid="stMainBlockContainer"]{max-width:1380px; padding:2rem 1.5rem 8.5rem}
[data-testid="stElementContainer"]:has(> [data-testid="stHtml"] > style),
[data-testid="stElementContainer"]:has(> [data-testid="stHtml"] > script){display:none}
*:focus-visible{outline:2px solid var(--mint) !important; outline-offset:2px}
::selection{background:rgba(126,232,208,.35)}
h1,h2,h3{letter-spacing:-.02em; font-weight:650}
a{color:var(--mint)}
[data-testid="stCaptionContainer"], .muted{color:var(--muted)}
hr{border-color:var(--line)}

/* ---------- the floating window ---------- */
.st-key-window{
  position:relative; border-radius:42px; padding:1.25rem 1.5rem 1.75rem; min-height:72vh;
  background:var(--glass); border:1px solid rgba(255,255,255,.2);
  backdrop-filter:blur(28px) saturate(1.35); -webkit-backdrop-filter:blur(28px) saturate(1.35);
  box-shadow:0 3rem 8rem -3rem rgba(0,0,0,.55), inset 0 1px 0 rgba(255,255,255,.28);
  transform:perspective(1800px) rotateY(calc(var(--sx) * 3deg)) rotateX(calc(var(--sy) * -2.4deg))
            translate3d(calc(var(--sx) * -8px), calc(var(--sy) * -6px), 0);
  transition:transform .7s var(--out);
  animation:rise .95s var(--out) both;
}
.st-key-window::before{
  content:""; position:absolute; inset:0; border-radius:inherit; pointer-events:none;
  background:linear-gradient(160deg, rgba(255,255,255,.1), transparent 32%);
}
.st-key-topbar{animation:rise .8s .12s var(--out) both}
.st-key-rail{animation:rise .8s .22s var(--out) both}
.st-key-content{animation:rise .8s .32s var(--out) both}
[data-testid="stBottom"]{animation:rise .8s .45s var(--out) both}
@keyframes rise{from{opacity:0; translate:0 24px; scale:.985} to{opacity:1; translate:0 0; scale:1}}
@keyframes msg-in{from{opacity:0; translate:0 10px} to{opacity:1; translate:0 0}}
@keyframes pulse{0%,100%{opacity:.35} 50%{opacity:1}}
@keyframes float-y{0%,100%{translate:0 0} 50%{translate:0 -7px}}

/* ---------- top bar ---------- */
.brand{display:flex; align-items:center; gap:.75rem; min-height:44px}
.brand-mark{
  width:40px; height:40px; border-radius:14px; display:grid; place-items:center;
  background:var(--grad); color:#0b1412; box-shadow:0 10px 24px -10px rgba(126,232,208,.8);
}
.brand-name{font-weight:700; font-size:1.12rem; letter-spacing:-.02em; line-height:1.1}
.brand-sub{font-size:.76rem; color:var(--muted); font-weight:500}
.status-chip{
  display:inline-flex; align-items:center; gap:.5rem; padding:.45rem .9rem; border-radius:999px;
  background:var(--card); border:1px solid var(--line); font-size:.82rem; font-weight:600; white-space:nowrap;
}
.status-chip .dot{width:8px; height:8px; border-radius:50%; background:var(--mint); box-shadow:0 0 10px rgba(126,232,208,.8)}
.status-chip.warn .dot{background:var(--amber); box-shadow:0 0 10px rgba(242,220,155,.7)}
.st-key-status{display:flex; justify-content:flex-end}

[data-testid="stButtonGroup"]{
  position:relative; isolation:isolate; display:inline-flex; gap:2px; padding:5px; border-radius:999px;
  background:rgba(255,255,255,.07); border:1px solid var(--line); margin-inline:auto;
}
[data-testid="stButtonGroup"] button{
  position:relative; z-index:1; border:0 !important; border-radius:999px !important; background:transparent !important;
  color:var(--muted) !important; font-weight:600; padding:.5rem 1.05rem; min-height:40px;
  transition:color .35s var(--ease), background .35s var(--ease), scale .3s var(--spring);
}
[data-testid="stButtonGroup"] button:hover{color:#fff !important; scale:1.02}
[data-testid="stButtonGroup"] [role="radiogroup"]{display:flex; gap:2px}
[data-testid="stButtonGroup"] button[aria-checked="true"]{background:rgba(255,255,255,.94) !important; color:#0b1412 !important}
.fx-nav [data-testid="stButtonGroup"] button[aria-checked="true"]{background:transparent !important}
.nav-indicator{
  position:absolute; left:0; top:0; border-radius:999px; background:rgba(255,255,255,.95); z-index:-1; pointer-events:none;
  box-shadow:0 8px 22px -10px rgba(126,232,208,.9);
  transition:transform .55s var(--out), width .55s var(--out), height .55s var(--out), opacity .3s;
}
.st-key-topbar{align-items:center}

/* ---------- icon rail ---------- */
.st-key-rail{
  align-items:center; gap:.45rem; width:64px; padding:10px; border-radius:26px;
  background:var(--card); border:1px solid var(--line); position:sticky; top:1rem;
}
.st-key-rail button{
  width:44px; height:44px; min-height:44px; padding:0; border-radius:16px !important; border:0 !important;
  background:transparent !important; color:var(--muted) !important;
  transition:scale .3s var(--spring), background .3s var(--ease), color .3s var(--ease);
}
.st-key-rail button:hover{scale:1.1; background:rgba(255,255,255,.12) !important; color:#fff !important}
.st-key-rail button[kind="primary"]{background:rgba(255,255,255,.94) !important; color:#0b1412 !important}
.st-key-rail button p{
  position:absolute; width:1px; height:1px; overflow:hidden; clip:rect(0 0 0 0); white-space:nowrap;
}
.st-key-rail button [data-testid="stIconMaterial"]{font-size:1.4rem}
.st-key-rail hr{width:26px; margin:.15rem 0}

/* ---------- buttons, inputs ---------- */
[data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-primary"], [data-testid="stFormSubmitButton"] button{
  border-radius:999px; font-weight:600; transition:scale .3s var(--spring), background .3s var(--ease), border-color .3s var(--ease);
}
[data-testid="stBaseButton-secondary"]{background:rgba(255,255,255,.07); border:1px solid var(--line-strong); color:#fff}
[data-testid="stBaseButton-secondary"]:hover{background:var(--card-hover); border-color:rgba(126,232,208,.55); color:#fff; scale:1.02}
[data-testid="stBaseButton-primary"], [data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"]{
  background:var(--grad); color:#0b1412; border:0; box-shadow:0 12px 28px -14px rgba(126,232,208,.9);
}
[data-testid="stBaseButton-primary"]:hover{scale:1.02; filter:brightness(1.05); color:#0b1412}
[data-testid="stBaseButton-primary"]:disabled{opacity:.45; filter:grayscale(.4)}
[data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea{
  background:var(--card); border:1px solid var(--line); border-radius:18px; color:#fff;
}
[data-baseweb="select"] > div{background:var(--card) !important; border:1px solid var(--line) !important; border-radius:18px !important}
[data-baseweb="popover"] [role="listbox"]{background:#262a27 !important}
[data-testid="stSlider"] [role="slider"]{background:var(--mint) !important}
[data-testid="stAlert"]{border-radius:20px; background:var(--card); border:1px solid var(--line)}
[data-testid="stFileUploaderDropzone"]{
  background:var(--card); border:1px dashed rgba(126,232,208,.5); border-radius:26px; padding:1.4rem;
  transition:background .3s var(--ease), border-color .3s var(--ease);
}
[data-testid="stFileUploaderDropzone"]:hover{background:var(--card-hover); border-color:var(--mint)}
[data-testid="stExpander"], [data-testid="stStatus"]{
  background:var(--card); border:1px solid var(--line) !important; border-radius:22px; overflow:hidden;
}
[data-testid="stExpander"] summary{padding:.7rem 1rem; background:transparent}
[data-testid="stExpander"] summary:hover{background:rgba(255,255,255,.05)}
[data-testid="stExpander"] summary span{display:inline-flex; align-items:center; gap:.55rem}
[data-testid="stExpander"] summary p{margin:0; font-weight:600}
[data-testid="stExpanderDetails"]{animation:msg-in .35s var(--out) both}
[data-testid="stPopoverBody"]{background:#262a27; border:1px solid var(--line); border-radius:20px}

/* ---------- chat ---------- */
[data-testid="stChatMessage"]{background:transparent; padding:.35rem 0; gap:.8rem; animation:msg-in .45s var(--out) both}
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]){
  flex-direction:row-reverse; margin-left:auto; width:fit-content; max-width:80%;
  background:var(--card); border:1px solid var(--line); border-radius:24px 24px 8px 24px; padding:.65rem 1.05rem;
}
[data-testid="stChatMessage"]:has([aria-label="Chat message from assistant"]){
  background:rgba(255,255,255,.045); border:1px solid rgba(255,255,255,.1); border-radius:8px 28px 28px 28px;
  padding:1.1rem 1.35rem; line-height:1.65;
}
[data-testid="stChatMessageAvatarCustom"]{background:rgba(255,255,255,.14); color:#fff; border-radius:12px}
[data-testid="stChatMessageAvatarCustom"] *{color:inherit !important}
[data-testid="stChatMessage"]:has([aria-label="Chat message from assistant"]) [data-testid="stChatMessageAvatarCustom"]{background:var(--grad); color:#0b1412}
[data-testid="stChatMessageContent"]{overflow-wrap:anywhere; min-width:0}
[data-testid="stChatMessageContent"] p{margin-bottom:.6rem}
pre, [data-testid="stCode"] pre{
  background:rgba(0,0,0,.38) !important; border:1px solid var(--line); border-radius:16px; overflow-x:auto; max-width:100%;
}
[data-testid="stMarkdownContainer"] table{display:block; max-width:100%; overflow-x:auto; border-collapse:collapse}
[data-testid="stMarkdownContainer"] th, [data-testid="stMarkdownContainer"] td{border:1px solid var(--line); padding:.4rem .7rem}

[data-testid="stBottom"], [data-testid="stBottom"] > div{background:transparent !important}
[data-testid="stBottom"]::before{content:""; position:absolute; inset:-3rem 0 0; pointer-events:none; background:linear-gradient(to top, rgba(10,13,12,.85) 25%, transparent)}
[data-testid="stBottomBlockContainer"]{max-width:1100px; padding:0 1.5rem 1.4rem}
[data-testid="stChatInput"]{
  background:rgba(86,90,82,.55); border:1px solid var(--line-strong); border-radius:30px;
  backdrop-filter:blur(24px) saturate(1.3); -webkit-backdrop-filter:blur(24px) saturate(1.3);
  box-shadow:0 2rem 4rem -1.6rem rgba(0,0,0,.65), inset 0 1px 0 rgba(255,255,255,.26);
  transition:box-shadow .35s var(--ease), border-color .35s var(--ease);
}
[data-testid="stChatInput"]:focus-within{border-color:rgba(126,232,208,.7); box-shadow:0 2rem 4rem -1.6rem rgba(0,0,0,.65), 0 0 0 3px rgba(126,232,208,.22)}
[data-testid="stChatInput"] > div{border:0 !important; border-radius:inherit !important; background:transparent !important; box-shadow:none !important}
[data-testid="stChatInputTextArea"]{background:transparent !important; color:#fff}
/* the pill shows the focus ring (via :focus-within), so the textarea inside needs none of its own */
[data-testid="stChatInputTextArea"]:focus-visible{outline:none !important}
[data-testid="stChatInput"] textarea::placeholder{color:var(--muted)}
[data-testid="stChatInputSubmitButton"]{background:var(--grad) !important; color:#0b1412 !important; border-radius:50%; transition:scale .3s var(--spring)}
[data-testid="stChatInputSubmitButton"]:hover{scale:1.08}

/* ---------- content blocks ---------- */
.hero{display:flex; flex-direction:column; align-items:center; text-align:center; padding:2.4rem 1rem 1.2rem; gap:.9rem}
.hero img{animation:float-y 6s var(--ease) infinite; filter:drop-shadow(0 18px 28px rgba(60,196,180,.35))}
.hero h1{font-size:clamp(2.1rem, 4.4vw, 3.2rem); line-height:1.04; letter-spacing:-.035em; font-weight:700; margin:.3rem 0 0; text-wrap:balance}
.hero p{color:var(--muted); font-size:1.08rem; max-width:44ch; margin:0; text-wrap:balance}
.st-key-suggest button{
  height:auto; min-height:68px; padding:1rem 1.25rem; border-radius:24px !important; text-align:left; justify-content:flex-start;
  white-space:normal; line-height:1.4; background:var(--card) !important; border:1px solid var(--line) !important;
  transition:translate .35s var(--out), background .3s var(--ease), border-color .3s var(--ease);
}
.st-key-suggest button:hover{translate:0 -3px; background:var(--card-hover) !important; border-color:rgba(126,232,208,.5) !important; scale:1}
.st-key-suggest button p{font-weight:600; text-align:left; white-space:normal !important; overflow:visible !important; text-overflow:clip !important}
.st-key-suggest button > div, .st-key-suggest button span[data-has-shortcut]{justify-content:flex-start !important; width:100%; text-align:left}

.panel{background:var(--card); border:1px solid var(--line); border-radius:28px; padding:1.1rem 1.25rem; margin-bottom:.9rem}
.panel h3{font-size:1rem; margin:0 0 .75rem}
.tiles{display:grid; grid-template-columns:1fr 1fr; gap:.6rem}
.tile{background:rgba(255,255,255,.06); border:1px solid rgba(255,255,255,.1); border-radius:20px; padding:.75rem .9rem}
.tile b{display:block; font-size:1.7rem; line-height:1.1; letter-spacing:-.03em}
.tile span{font-size:.78rem; color:var(--muted)}
.kv{display:flex; justify-content:space-between; gap:1rem; padding:.45rem 0; border-bottom:1px solid rgba(255,255,255,.08); font-size:.9rem}
.kv:last-child{border-bottom:0}
.kv span:first-child{color:var(--muted)}
.kv span:last-child{text-align:right; overflow-wrap:anywhere}
.page-title{font-size:1.7rem; letter-spacing:-.03em; margin:.2rem 0 .2rem; font-weight:700}
.page-lede{color:var(--muted); margin:0 0 1.1rem; max-width:62ch}

.badge{display:inline-flex; align-items:center; gap:.4rem; padding:.2rem .65rem; border-radius:999px; font-size:.78rem; font-weight:600;
  background:rgba(255,255,255,.08); border:1px solid var(--line); white-space:nowrap}
.badge.ok{color:var(--mint); border-color:rgba(126,232,208,.4)}
.badge.busy{color:var(--lime); border-color:rgba(227,251,176,.4)}
.badge.busy .glyph{animation:pulse 1.2s var(--ease) infinite}
.badge.bad{color:var(--coral); border-color:rgba(255,179,163,.45)}
.chip{display:inline-block; padding:.15rem .6rem; border-radius:999px; font-size:.76rem; font-weight:600;
  background:rgba(255,255,255,.08); border:1px solid var(--line); color:var(--muted); margin-right:.35rem}
.chip.cited{color:#0b1412; background:var(--grad); border:0}
.doc-name{font-weight:650; overflow-wrap:anywhere}
.doc-row{display:flex; flex-wrap:wrap; align-items:center; gap:.5rem .9rem}
.src-head{display:flex; flex-wrap:wrap; align-items:center; gap:.4rem; margin:.5rem 0 .3rem}
.src-n{display:inline-grid; place-items:center; width:26px; height:26px; border-radius:9px; background:var(--grad); color:#0b1412; font-weight:700; font-size:.82rem}
.src-name{font-weight:650; overflow-wrap:anywhere; margin-right:.2rem}
[data-testid="stText"]{white-space:pre-wrap; overflow-wrap:anywhere; color:rgba(255,255,255,.82); font-size:.92rem; line-height:1.6;
  font-family:'Manrope', system-ui, sans-serif}
[data-testid="stMetricValue"]{letter-spacing:-.03em}


/* shell layout: rail fixed width, content takes the rest and never wraps beneath it */
[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-rail){flex-wrap:nowrap}
[data-testid="stColumn"]:has(.st-key-content){flex:1 1 0 !important; width:auto !important; min-width:0 !important}

[data-testid="stPopoverButton"]{
  background:rgba(255,255,255,.07) !important; border:1px solid var(--line-strong) !important; border-radius:999px !important;
  color:#fff !important; font-weight:600; transition:scale .3s var(--spring), background .3s var(--ease), border-color .3s var(--ease);
}
[data-testid="stPopoverButton"]:hover{background:var(--card-hover) !important; border-color:rgba(126,232,208,.55) !important; scale:1.02}

/* keyed cards (document and conversation rows) */
[class*="st-key-card-"]{background:var(--card); border:1px solid var(--line); border-radius:24px; padding:1rem 1.2rem;
  margin-bottom:.7rem; transition:translate .35s var(--out), background .3s var(--ease)}
[class*="st-key-card-"]:hover{translate:0 -2px; background:var(--card-hover)}
[data-testid="stColumn"]:has(.st-key-rail){flex:0 0 76px !important; width:76px !important; min-width:76px !important}
.st-key-content{min-width:0}

/* ---------- responsive ---------- */
@media (max-width: 900px){
  [data-testid="stMainBlockContainer"]{padding:.8rem .55rem 8rem}
  .st-key-window{border-radius:30px; padding:1rem .85rem 1.3rem; transform:none !important; backdrop-filter:blur(18px) saturate(1.2)}
  [data-testid="stColumn"]:has(.st-key-rail){display:none !important}
  .st-key-topbar [data-testid="stHorizontalBlock"], [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-rail){
    flex-direction:column; gap:.8rem}
  .st-key-workspace [data-testid="stHorizontalBlock"]{flex-direction:column; gap:.8rem}
  .st-key-context .panel{display:none}
  .st-key-topbar [data-testid="stColumn"], .st-key-shell [data-testid="stColumn"], .st-key-workspace [data-testid="stColumn"]{
    width:100% !important; flex:1 1 100% !important; min-width:0 !important}
  [data-testid="stButtonGroup"]{max-width:100%; overflow-x:auto; flex-wrap:nowrap; justify-content:flex-start; scrollbar-width:none}
  [data-testid="stButtonGroup"] button{white-space:nowrap; flex:0 0 auto}
  .st-key-status{justify-content:flex-start}
  [data-testid="stChatMessage"]:has([aria-label="Chat message from user"]){max-width:94%}
  [data-testid="stChatMessage"]:has([aria-label="Chat message from assistant"]){padding:.9rem 1rem}
  [data-testid="stBottomBlockContainer"]{padding:0 .6rem .8rem}
  .tiles{grid-template-columns:1fr 1fr}
}
@media (hover:none), (pointer:coarse){ .st-key-window{transform:none !important} }
@media (prefers-reduced-motion: reduce){
  *, *::before, *::after{animation-duration:.001ms !important; animation-iteration-count:1 !important; transition-duration:.001ms !important; scroll-behavior:auto !important}
  .st-key-window{transform:none !important}
}
"""


def inject_theme() -> None:
    st.html(f"<style>{CSS}</style>")
