# DQN Pong – dve siete rôznej úrovne, pohľad dovnútra siete, hra proti človeku

**English:** code for the preprint *Inside Two Deep Q-Networks: Training Budget, Model Selection and
Overfitting to the Evaluator in a Two-Player Paddle Game* (M. M. Kralik, 2026),
[ResearchGate](https://www.researchgate.net/publication/419073991_Inside_Two_Deep_Q-Networks_Training_Budget_Model_Selection_and_Overfitting_to_the_Evaluator_in_a_Two-Player_Paddle_Game) ·
PDF: [`paper/DQN_paper.pdf`](paper/DQN_paper.pdf).
Two Dueling Double-DQN agents (novice / expert) learn a Pong-like game; trained models are in
`models/*.onnx` and run on CUDA, Intel NPU, Intel iGPU or CPU. `play.py --lang en` starts the
interactive arena (watch the networks play, play against them, inspect activations and saliency live).
Quick start: see *Inštalácia* and *Postup* below (`python play.py --lang en --backend auto`).

Projekt trénuje dve Deep Q-Network siete (rovnaká architektúra, rôzne dlhý tréning), exportuje ich
do **ONNX** a v jednoduchom **pygame** rozhraní ich nechá hrať proti sebe alebo proti človeku.
Panel vpravo ukazuje, čo sa deje *vnútri* siete v každom snímku.

## Inštalácia (Windows, PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\pip install -r requirements.txt
```

## Postup

```powershell
.\.venv\Scripts\python train.py --agent novice
.\.venv\Scripts\python train.py --agent expert
.\.venv\Scripts\python export_onnx.py
.\.venv\Scripts\python play.py
.\.venv\Scripts\python analyze.py
```

Každá sieť sa trénuje **samostatným procesom** (môžu bežať aj súčasne na jednej GPU). Výstupy:
`runs/<agent>/log.csv`, `runs/<agent>/checkpoints/` (snímka každých N krokov – pre analýzu vývoja učenia),
`runs/<agent>/best.pt` (najlepší podľa validácie), `last.pt`.

## Siete

| | Novic | Expert |
|---|---|---|
| Architektúra | Dueling MLP 8→128→128→(V, A×3), LayerNorm | rovnaká |
| Tréning | 175 tis. krokov, len skriptovaní súperi | až 4 mil. krokov + self-play, early stopping |
| Výber modelu | najlepší checkpoint podľa validácie | to isté |

Algoritmus: **Double DQN** + **Dueling** hlavy, Huber loss, soft target update (τ = 0.005),
replay buffer uložený priamo v GPU pamäti, 32 paralelných hier, ε-greedy prieskum.

Vstup siete (8 čŕt, zrkadlené tak, že vlastná pálka je vždy vľavo – jedna sieť hrá za obe strany):
`ball_x, ball_y, ball_vx, ball_vy, own_y, opp_y, ball_y-own_y, paddle_h`. Akcie: `STAY, UP, DOWN`.
Odmena: +1 gól, −1 inkasovaný gól, +0.1 za odpálenie.

## Ochrana pred preučením (overfitting)

V RL sa agent "preučí" najmä na konkrétneho súpera a konkrétnu fyziku. Preto:

1. **Randomizácia domény** – výška pálok ±15 %, rýchlosť lopty ±15 % v každej výmene.
2. **Šum na vstupe** (σ = 0.01) – sieť sa nespolieha na presné hodnoty.
3. **Rôznorodí súperi** – každá výmena má nového skriptovaného súpera s náhodnou rýchlosťou, šumom,
   reakčnou vzdialenosťou a (ne)schopnosťou predikovať dopad. Expert navyše hrá proti **poolu
   zmrazených vlastných kópií** (self-play), aby sa nepreučil na skriptované správanie.
4. **AdamW weight decay** (1e-4), **LayerNorm**, **orezanie gradientu** (10).
5. **Oddelená validačná sada** súperov a fyziky mimo tréningovej distribúcie (rýchlejšia lopta),
   na ktorej sa robí **výber modelu a early stopping** – nie podľa tréningového skóre.
6. **Oddelená testovacia sada** (iné seedy, menšie pálky, rýchlejšia lopta, dokonalý prediktor) –
   použitá iba raz v `analyze.py`, reportuje sa v článku.
7. **Výber modelu cez ligu** (`select_model.py`, spúšťa sa automaticky na konci tréningu): checkpointy
   tej istej siete hrajú turnaj každý s každým a skóre = 0,5 · validácia + 0,5 · liga. Druhá sieť sa
   pri tom nepoužíva. Dôvod: v pilotnom behu (`runs_v1/`) model vybraný iba podľa skriptovaných súperov
   s novicom **prehral** (31 % bodov), hoci neskoršie checkpointy toho istého behu vyhrávali až 91 %.
8. Logovanie **generalizačnej medzery** (tréning − validácia) a **nadhodnocovania Q**
   (predikované Q vs. skutočný diskontovaný výnos).

## GPU / NPU

`play.py --backend X`:

| backend | zariadenie |
|---|---|
| `cuda` | ONNX Runtime + CUDA (NVIDIA RTX) |
| `tensorrt` | ONNX Runtime + TensorRT (ak je nainštalovaný TensorRT) |
| `npu` | OpenVINO na Intel AI Boost NPU |
| `ov-gpu` | OpenVINO na integrovanej Intel Arc GPU |
| `cpu` | ONNX Runtime CPU |
| `auto` | cuda → npu → cpu |

ONNX model má **statický batch 9**: riadok 0 je aktuálny stav, riadky 1–8 sú ten istý stav s malou
perturbáciou jednej vstupnej črty. Jedným behom tak dostaneme Q-hodnoty aj **citlivosť siete na
každý vstup** (saliency) bez gradientov – a statický tvar zároveň umožňuje beh na NPU.
Pre takúto malú sieť je réžia volania GPU/NPU väčšia než samotný výpočet (CPU je najrýchlejší) –
to je samo o sebe zaujímavý výsledok, ktorý `analyze.py` meria.

## Rozhranie `play.py`

- **1** Expert vs Novic, **2** Človek vs Expert, **3** Človek vs Novic, **4** vymenené strany
- **W/S** alebo šípky – tvoja pálka (vľavo)
- **TAB** – ktorú sieť zobraziť, **V** – panel, **T** – predikovaná dráha lopty, **P** pauza,
  **.** krok po snímku, **+/-** rýchlosť, **R** nová hra

Panel siete:
- **graf siete** – vstupy → 12 najaktívnejších neurónov h1 → 12 najaktívnejších h2 → akcie;
  hrany ukazujú *príspevok* (váha × aktivácia), zelená = podporuje, červená = potláča,
- **Q-hodnoty** pre STAY/UP/DOWN, **V(s)** (hodnota stavu z dueling hlavy), istota rozhodnutia,
- **vstupy a citlivosť** ∂Q/∂vstup – na čo sieť práve "pozerá",
- **mapy aktivácií** všetkých 128+128 neurónov,
- **časová os V(s)** s udalosťami (odpal, odraz od steny, gól) – vidno, ako sieť "očakáva" gól
  alebo úspešný odpal ešte pred tým, než nastane.

## Výskum

`analyze.py` vytvorí `results/figures/*.png`, `results/summary.json`, `results/results.md`
(krivky učenia, generalizačná medzera, nadhodnotenie Q, test na nevidených súperoch, turnaj,
vývoj experta cez checkpointy, mapy V(s) a politiky, saliency, PCA skrytej vrstvy, mŕtve neuróny,
latencia CUDA/NPU/CPU). Návrh článku je v `paper/`.
