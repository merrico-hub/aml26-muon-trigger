# Dataset di partenza per il progetto AML26 per il trigger dei muoni

Questo repository contiene un dataset minimale per lo sviulppo di un trigger ML dei muoni con la geometria del barrel di ATLAS.

Il dataset base è disponibile su Google Drive:
**[Scarica il dataset](https://drive.google.com/drive/folders/12TUWJ3EMsmmqt7MLPuF0NC02WimImRC3)**

---

## Installazione

```bash
git clone https://github.com/merrico-hub/aml26-muon-trigger.git
cd aml26-muon-trigger
conda env create -f environment_example.yml
conda activate aml26_l0muon
```

Copia il file di configurazione e modifica i percorsi:

```bash
cp config.example.yaml config.yaml
```

### Download del dataset

Il dataset base è disponibile su Google Drive:
**[Link al dataset](https://drive.google.com/drive/folders/12TUWJ3EMsmmqt7MLPuF0NC02WimImRC3)**

La cartella contiene subdataset separati: `ds_0`, `ds_1`, ... per il segnale
e `bg_ds_0`, `bg_ds_1`, ... per il fondo. Non è necessario scaricarli tutti —
il parametro `subdataset_ids` della classe `SimpleHitDataset` permette di
specificare quali subdataset caricare. Per iniziare è sufficiente `ds_0` e
`bg_ds_0`.

Scarica i subdataset desiderati nella cartella specificata come `raw_data_dir`
in `config.yaml`. Ogni notebook include una cella iniziale che verifica la
presenza dei file necessari e mostra il link al download in caso manchino.

---

## Configurazione (`config.yaml`)

Il file `config.yaml` (ignorato da git — non committarlo mai) contiene i
percorsi locali necessari per eseguire i notebook e un paio di valori di default per il training.
```yaml
raw_data_dir:  "/percorso/assoluto/alla/cartella/base"
proc_data_dir: "/percorso/assoluto/alla/cartella/proc"
results_dir:   "/percorso/assoluto/ai/risultati"
seed: 42
max_events: null
```

| Chiave | Descrizione |
|---|---|
| `raw_data_dir` | Cartella contenente i subdataset base (`ds_0`, `bg_ds_0`, ...) scaricati da Drive |
| `proc_data_dir` | Cartella dove `SimpleHitDataset` scrive la cache elaborata |
| `results_dir` | Cartella per i risultati del training (non usata nei notebook di esempio) |
| `seed` | Seed per la riproducibilità |
| `max_events` | Limite al numero di eventi da caricare (`null` = tutti) |

---

## La classe `SimpleHitDataset`

`SimpleHitDataset` è un dataset PyTorch minimale che legge gli array
strutturati base, li elabora e li mette in cache per un caricamento rapido.

### Utilizzo base

```python
from modules.dataset import SimpleHitDataset
from modules.config import load_config

cfg = load_config()

def hit_filter(h):
    return (h["mPhi"] == 0) & h["is_super_hit"]

sig = SimpleHitDataset(
    raw_dir        = cfg["raw_data_dir"],
    processed_dir  = cfg["proc_data_dir"],
    prefix         = "ds",            # "ds" = segnale, "bg_ds" = fondo
    hit_fields     = ["s_layer_i", "g_eta", "g_r"],
    label_fields   = ["trk_pt", "n_muons"],
    hit_filter     = hit_filter,
    subdataset_ids = [0],             # carica solo ds_0
    max_hits       = 50,              # scarta eventi con più di 50 hit
    mmap           = False,           # carica tutto in RAM
)
```

### Come funziona

**Cache:** ogni configurazione (`hit_fields`, `label_fields`, `hit_filter`,
`subdataset_ids`, `max_hits`) produce una cache separata, identificata da
un hash SHA-256. La cache viene rigenerata automaticamente se la
configurazione cambia o se si passa `force=True`.

**Processing:** per ogni evento viene applicato `hit_filter` sugli hit grezzi,
quindi gli eventi con più di `max_hits` hit vengono scartati (meno dello 0.1%
con il default `max_hits=50`). Le colonne selezionate in `hit_fields` vengono
estratte e riempite in una matrice `(max_hits, F)` con padding a zero.

**Hit labels:** ogni hit riceve un'etichetta int8:
- `1` = hit prodotto dal muone (solo nei dataset segnale, basato sul campo `is_signal`)
- `-1` = hit di fondo
- `0` = slot di padding

Il padding è riconoscibile da `hit_labels == 0`, quindi non serve una
maschera separata.

**Output di `__getitem__`:** la classe restituisce una tupla
`(hits, hit_labels, labels, event_id)` dove tutti gli elementi hanno
dimensione fissa, compatibile con il DataLoader standard di PyTorch.

**Campi derivati:** campi non presenti nell'array strutturato ma calcolabili
da esso possono essere aggiunti al dizionario `DERIVED_FIELDS` a livello di
modulo. `g_r` (raggio nel piano trasverso) è già incluso, calcolato dai
raggi nominali dei super-layer.

```python
from modules.dataset import DERIVED_FIELDS
DERIVED_FIELDS["g_r"] = lambda h: np.sqrt(
    h["g_x"]**2 + h["g_y"]**2
).astype(np.float32)
```

### Mescolare segnale e fondo

Segnale e fondo vengono caricati separatamente in modo da poterne controllare
la proporzione:

```python
bkg = SimpleHitDataset(..., prefix="bg_ds", ...)

train_sig, val_sig, test_sig = sig.split([0.8, 0.1, 0.1], seed=42)
train_bkg, val_bkg, test_bkg = bkg.split([0.8, 0.1, 0.1], seed=42)

from torch.utils.data import ConcatDataset, DataLoader
loader = DataLoader(
    ConcatDataset([train_sig, train_bkg]),
    batch_size=256, shuffle=True,
)
```

---

## Notebook

### `analisi_array_base.ipynb`

Carica direttamente gli array strutturati base (`events.npy`, `hits.npy`,
`event_indices.npy`) senza usare la classe dataset, e introduce la libreria
**awkward-array** per lavorare con strutture dati di lunghezza variabile.

Contenuto:
- Descrizione di tutti i campi degli array base
- Ricostruzione della struttura jagged con `ak.unflatten`
- Accesso a campi nominati
- Distribuzione del numero di hit e analisi degli eventi scartati
  al variare di `max_hits`

### `esempio_dataset.ipynb`

Mostra come usare `SimpleHitDataset` per caricare, ispezionare e
visualizzare i dati in forma elaborata.

Contenuto:
- Caricamento di segnale e fondo con filtro e selezione di colonne
- Ispezione degli array cache (`hits`, `hit_labels`, `labels`, `event_index`)
- Distribuzione del numero di hit per tipo (muone, fondo, totale)
- Distribuzione di `trk_pt` e `trk_eta` per eventi segnale
- Scatter plot degli hit e visualizzazione di singoli eventi (`plot_event`)
- Struttura ragged tramite `ak_hits`
- Costruzione di un DataLoader e ispezione di una batch

---

## Struttura della cache

```
proc_data_dir/
  {config_hash}/
    ds/
      hits.npy          (N, max_hits, F)  float32   hit features con padding
      hit_labels.npy    (N, max_hits)     int8      1=muone, -1=fondo, 0=pad
      labels.npy        (N, L)            float32   label di evento
      event_index.npy   (N,) strutturato: event_id, event_i, subevent_i,
                                          is_signal, n_hits
      metadata.json     configurazione, HL, GL, subdataset sorgente
    bg_ds/
      (stessa struttura)
```

---

## Note
- `event_id` è un indice denso (0, 1, 2, ...) assegnato in ordine di apparizione; non coincide con `event_i` dei dati grezzi
- `config.yaml` è ignorato da git: ogni utente mantiene i propri percorsi locali
