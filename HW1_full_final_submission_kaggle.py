# -*- coding: utf-8 -*-
# Python version of HW1_full_final_submission_kaggle.ipynb.
# Run with the competition CSVs, a GPU, and Internet access for the model.
# Set SMOKE_TEST = True for a short test; the saved notebook used False.

# %% [markdown]
# # Arabic Medical Question Classification
#
# **Team:** احمد سعود, طارق الصباغ التاجي, محمد معاذ سويد
#
# This notebook classifies Arabic medical questions into ten categories using an ensemble of MARBERTv2 and lexical models. MARBERTv2 is first adapted to medical question text, then nine classifiers are fine-tuned with different random seeds. In parallel, word and character TF-IDF features train SVM and NB-SVM models. Their predictions are combined with the transformer average to produce the final submission.
#
# The final models are fitted on training and validation data; therefore, this final fit has no independent validation score.

# %% [markdown]
# ## 1. Domain-adaptive pretraining (Lab 4)
#
# The masked-language-model stage uses only training questions, with a held-out text subset for perplexity. It saves the adapted encoder for the classifier stage.

# %%
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import (AutoTokenizer, AutoModel, AutoModelForMaskedLM, AutoModelForSequenceClassification,
                          DataCollatorForLanguageModeling, get_linear_schedule_with_warmup)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU')

# %%
# ---- All settings in one place ----
SMOKE_TEST = False      # True = quick check (2,000 questions, 1 epoch). False = the real run.

BASE_MODEL = 'UBC-NLP/MARBERTv2'
DAPT_TEXT = 'train'     # 'train' = training questions only; 'all' = training + validation + test questions (text only)
EPOCHS = 2
MAX_LEN = 128           # same maximum length as the fine-tuning in Labs 2 and 3
BATCH_SIZE = 32
LR = 5e-5               # peak learning rate
WARMUP_RATIO = 0.06     # share of the weight updates used to raise the learning rate from 0 to its peak
WEIGHT_DECAY = 0.01
MLM_PROBABILITY = 0.15  # share of the tokens chosen for prediction in each question, as in BERT's pretraining
HELD_OUT = 2000         # questions kept out of training, to measure how well the model guesses hidden tokens
SEED = 42

OUT_DIR = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('.')
SAVE_DIR = OUT_DIR / ('MARBERTv2-dapt-SMOKE' if SMOKE_TEST else 'MARBERTv2-dapt')   # Lab 3 looks for a folder with this name under /kaggle/input

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# %%
# Find the folder that holds train.csv: under /kaggle/input on Kaggle, the current folder otherwise
required_data = ('train.csv', 'validation.csv', 'test.csv', 'sample_submission.csv', 'label_mapping.csv')
root = Path('/kaggle/input') if Path('/kaggle/input').is_dir() else Path('.')
data_dirs = sorted({p.parent for p in root.rglob('train.csv') if all((p.parent / f).is_file() for f in required_data)})
if len(data_dirs) != 1:
    raise ValueError(f'Expected exactly one competition data directory; found {data_dirs}')
DATA_DIR = data_dirs[0]
print('Data:', DATA_DIR)


def read(name):
    return pd.read_csv(DATA_DIR / name, encoding='utf-8-sig')  # utf-8-sig removes the BOM at the start of each file


def light_clean(text):   # same as Lab 3
    text = re.sub(r'[\u064B-\u0652\u0640]', '', text)        # remove tashkeel and tatweel
    text = re.sub(r'([^\W\d_])\1{2,}', r'\1', text)          # a letter repeated 3+ times -> one letter
    text = re.sub(r'(?<=\d)(?=[\u0621-\u064A])|(?<=[\u0621-\u064A])(?=\d)', ' ', text)  # space between a digit and an Arabic letter
    return ' '.join(text.split())                            # single spaces, no line breaks


files = {'train': ['train.csv'], 'all': ['train.csv', 'validation.csv', 'test.csv']}[DAPT_TEXT]
questions = pd.concat([read(name)['question'] for name in files]).map(light_clean)
questions = questions[questions != ''].drop_duplicates().sample(frac=1, random_state=SEED).tolist()   # shuffled
if SMOKE_TEST:
    questions = questions[:HELD_OUT + 2000]
    print('SMOKE TEST: 2,000 training questions only. Results in this mode mean nothing.')

held_out_texts, train_texts = questions[:HELD_OUT], questions[HELD_OUT:]
print(f'Text: {files} -> {len(train_texts)} questions for training, {len(held_out_texts)} held out')

# %%
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)


def encode(texts):
    enc = tokenizer(texts, truncation=True, max_length=MAX_LEN, return_special_tokens_mask=True)
    return [{key: enc[key][i] for key in enc} for i in range(len(texts))]   # one dict per question


train_examples, held_out_examples = encode(train_texts), encode(held_out_texts)

# Pads a batch to its longest question and chooses the tokens to predict ([CLS], [SEP] and padding are never chosen)
collator = DataCollatorForLanguageModeling(tokenizer, mlm=True, mlm_probability=MLM_PROBABILITY)
train_loader = DataLoader(train_examples, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collator)

torch.manual_seed(SEED)
held_out_batches = [collator(held_out_examples[i:i + 64]) for i in range(0, len(held_out_examples), 64)]

# One question as the model sees it, and the tokens it must guess (labels = -100 means "not chosen")
example = collator([train_examples[0]])
print(pd.DataFrame({
    'model input': tokenizer.convert_ids_to_tokens(example['input_ids'][0]),
    'to guess': [tokenizer.convert_ids_to_tokens(int(t)) if int(t) != -100 else '' for t in example['labels'][0]],
}).T)

# %%
model = AutoModelForMaskedLM.from_pretrained(BASE_MODEL).to(device)
use_amp = device.type == 'cuda'   # mixed precision: faster and lighter on GPU memory


def held_out_loss():
    """Average loss on the hidden tokens of the held-out questions (the same hidden tokens every time)."""
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for batch in held_out_batches:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = model(**batch).loss
            n = (batch['labels'] != -100).sum().item()   # number of hidden tokens in this batch
            total += loss.item() * n
            count += n
    return total / count


def make_optimizer(model, lr):   # same as Lab 3
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if name.endswith('bias') or 'LayerNorm' in name:
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW([{'params': decay, 'weight_decay': WEIGHT_DECAY},
                              {'params': no_decay, 'weight_decay': 0.0}], lr=lr)


before = held_out_loss()
print(f'Before: held-out loss {before:.3f}, perplexity {math.exp(before):.1f}')

# %%
torch.manual_seed(SEED)
epochs = 1 if SMOKE_TEST else EPOCHS
optimizer = make_optimizer(model, LR)
total_updates = len(train_loader) * epochs
scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP_RATIO * total_updates), total_updates)
scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

history = [{'epoch': 0, 'train_loss': np.nan, 'held_out_loss': before, 'perplexity': math.exp(before), 'minutes': 0.0}]
for epoch in range(1, epochs + 1):
    model.train()
    start, running_loss = time.perf_counter(), 0.0
    for step, batch in enumerate(train_loader, 1):
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, enabled=use_amp):
            loss = model(**batch).loss
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # limit the gradient size for stable updates
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        running_loss += loss.item()
        if step % 500 == 0:
            print(f'  epoch {epoch} step {step}/{len(train_loader)} loss {running_loss / step:.4f}')

    loss_now = held_out_loss()
    history.append({'epoch': epoch, 'train_loss': running_loss / len(train_loader), 'held_out_loss': loss_now,
                    'perplexity': math.exp(loss_now), 'minutes': (time.perf_counter() - start) / 60})
    print(f"epoch {epoch}: held-out loss {loss_now:.3f}, perplexity {math.exp(loss_now):.1f}")

history = pd.DataFrame(history).set_index('epoch')
history.to_csv(OUT_DIR / 'dapt_history.csv')
print(history.round(3))

# %%
encoder = AutoModel.from_pretrained(BASE_MODEL)   # MARBERTv2 without any head, with its pooler
missing, unexpected = encoder.load_state_dict(model.base_model.state_dict(), strict=False)
assert not unexpected and all(k.startswith('pooler.') for k in missing), (missing, unexpected)   # only the pooler is kept from the original

encoder.save_pretrained(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)
print('Saved to', SAVE_DIR, ':', sorted(p.name for p in SAVE_DIR.iterdir()))

check = AutoModelForSequenceClassification.from_pretrained(SAVE_DIR, num_labels=10)   # what Lab 3 does with it
del check

# %%
# Release the MLM and optimizer before fitting the classifiers.
del model, encoder, optimizer, scheduler, scaler, train_loader, train_examples, held_out_examples, held_out_batches
import gc
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# %% [markdown]
# ## 2. Prepare the labeled data and fit the lexical branch (Labs 10, 12 and 14)
#
# Unify category spellings and remove exact question groups with conflicting labels. Fit word and character TF-IDF, a balanced SVM and one-vs-rest NB-SVMs on the combined training and validation data. The fixed temperatures come from earlier grouped out-of-fold experiments.

# %%
import gc
import os
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from nltk.stem.isri import ISRIStemmer
from scipy.sparse import diags, hstack
from scipy.special import log_softmax, softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

NOTEBOOK_START = time.time()
SMOKE_TEST = SMOKE_TEST
NEW_SEEDS = [45, 46, 47, 48, 49, 50]   # trained in this order while the time budget allows
TIME_BUDGET_MINUTES = 140              # minutes left minus about 40
SEED_MINUTES = 20                      # first estimate for one 3-epoch seed on a T4; replaced by the measured time
EPOCHS = 3
DAPT_MODEL_DIR = SAVE_DIR                  # exact folder of the Lab 4 MARBERTv2-dapt model if several are attached
SEED = 42
LEXICAL_WEIGHT = 0.30                  # Lab 11/12 log-blend weight, kept fixed
# Out-of-fold temperatures printed by Lab 12's full run (recomputed identically by Lab 11)
TEMPERATURES = {'svm': 0.298538261891796, 'nbsvm': 0.35481338923357547}
ON_KAGGLE = Path('/kaggle/input').is_dir()
INPUT_ROOT = Path('/kaggle/input') if ON_KAGGLE else Path('lab_outputs')
OUT_DIR = Path('/kaggle/working') if ON_KAGGLE else Path('.')
SUFFIX = '_SMOKE' if SMOKE_TEST else ''
assert not {42, 43, 44} & set(NEW_SEEDS), 'Seeds 42-44 already exist in Lab 10; a repeated seed gives an almost identical model.'

def find_in_input(pattern):
    return sorted(Path(folder) / name for folder, _, files in os.walk(INPUT_ROOT, followlinks=True)
                  for name in files if Path(name).match(pattern))

required_data = ('train.csv', 'validation.csv', 'test.csv', 'sample_submission.csv', 'label_mapping.csv')
data_dirs = [p.parent for p in find_in_input('train.csv')
             if all((p.parent / name).is_file() for name in required_data)]
if not data_dirs and all(Path(name).is_file() for name in required_data):
    data_dirs = [Path('.')]
if len(data_dirs) != 1:
    raise ValueError(f'Expected one competition data directory. Found {data_dirs}.')
train, val, test, sample, mapping = [pd.read_csv(data_dirs[0] / name, encoding='utf-8-sig') for name in required_data]

# Same label unification and conflict filtering as Labs 10-13
label_fixes = {
    'امراض العيون': 'أمراض العيون',
    'امراض الاطفال': 'أمراض الأطفال',
    'صحة الاسنان': 'صحة الأسنان',
    'امراض الدم': 'أمراض الدم',
    'امراض الجهاز التنفسي': 'أمراض الجهاز التنفسي',
}
label_to_id = dict(zip(mapping.category, mapping.label_id))
LABEL_IDS = sorted(label_to_id.values())
NUM_LABELS = len(LABEL_IDS)
assert list(sample.columns) == ['id', 'category'] and test.id.equals(sample.id)

def add_labels(frame):
    frame['category'] = frame.category.str.strip().replace(label_fixes)
    frame['label'] = frame.category.map(label_to_id)
    if frame.label.isna().any():
        raise ValueError('Found a missing or unknown category.')
    frame['label'] = frame.label.astype(int)

def drop_conflicts(frame):
    distinct = frame.groupby('group').category.transform('nunique')
    return frame.loc[distinct == 1].reset_index(drop=True)

for frame in (train, val, test):
    frame['group'] = frame.question.str.split().str.join(' ')
for frame in (train, val):
    add_labels(frame)
train = drop_conflicts(train)
if SMOKE_TEST:
    train = train.sample(n=3000, random_state=SEED).reset_index(drop=True)
    print('SMOKE TEST: 3,000 rows, one seed, one epoch. Scores and files mean nothing.')
print(f'Train: {len(train):,} | validation: {len(val):,} | test: {len(test):,}')

# %%
PUNCT_FOR_STEMMING = re.compile(r'[^\w\sً-ْ]')
LETTER_DIGIT_BOUNDARY = re.compile(r'(?<=\d)(?=[ء-ي])|(?<=[ء-ي])(?=\d)')
stemmer = ISRIStemmer()
stem_cache = {}

def light_clean(question):
    text = re.sub(r'[ً-ْـ]', '', question)
    text = re.sub(r'([^\W\d_])\1{2,}', r'\1', text)
    return ' '.join(LETTER_DIGIT_BOUNDARY.sub(' ', text).split())

def prepare(frame):
    frame['text'] = frame.question.map(light_clean)
    frame['light'] = frame.text.map(lambda text: re.sub(r'[^\w\s]', ' ', text).lower())
    raw = frame.question.map(lambda question: PUNCT_FOR_STEMMING.sub(' ', question))
    frame['raw_tokens'] = raw.map(str.split)
    heavy = raw.map(lambda text: LETTER_DIGIT_BOUNDARY.sub(' ', text.lower()).replace('ة', 'ه').replace('ى', 'ي'))

    def stems(text):
        result = []
        for word in text.split():
            if word not in stem_cache:
                stem_cache[word] = stemmer.stem(word)
            result.append(stem_cache[word])
        return result

    frame['stems'] = heavy.map(stems)

for frame in (train, val, test):
    prepare(frame)

def fit_lexical(fit_frame, predict_frames):
    """Fit the same two branches on a shared sparse feature matrix."""
    top = {word for word, _ in Counter(
        word for tokens in fit_frame.raw_tokens for word in tokens
    ).most_common(10)}

    def word_text(frame):
        return [' '.join(stem for stem in tokens if stem not in top) for tokens in frame.stems]

    words = TfidfVectorizer(token_pattern=r'\S+', lowercase=False, ngram_range=(1, 2),
                            min_df=2, sublinear_tf=True)
    chars = TfidfVectorizer(analyzer='char_wb', lowercase=False, ngram_range=(2, 5),
                            min_df=3, sublinear_tf=True)
    x = hstack([words.fit_transform(word_text(fit_frame)), chars.fit_transform(fit_frame.light)], format='csr')
    other = [hstack([words.transform(word_text(frame)), chars.transform(frame.light)], format='csr')
             for frame in predict_frames]
    y = fit_frame.label.to_numpy()

    svm = LinearSVC(C=0.2, class_weight='balanced', random_state=SEED).fit(x, y)
    assert svm.classes_.tolist() == LABEL_IDS
    result = [{'svm': svm.decision_function(rows), 'nbsvm': np.zeros((rows.shape[0], NUM_LABELS))}
              for rows in other]

    # Reweight the sparse features separately for each one-vs-rest SVM.
    for category in LABEL_IDS:
        positive = y == category
        positive_totals = 1.0 + np.asarray(x[positive].sum(axis=0)).ravel()
        negative_totals = 1.0 + np.asarray(x[~positive].sum(axis=0)).ravel()
        ratio = np.log((positive_totals / positive_totals.sum()) / (negative_totals / negative_totals.sum()))
        scale = diags(ratio)
        positive_weight = len(y) / (NUM_LABELS * positive.sum())
        binary = LinearSVC(C=0.3, class_weight={1: positive_weight, 0: 1.0}, random_state=SEED)
        binary.fit(x @ scale, positive.astype(int))
        for scores, rows in zip(result, other):
            scores['nbsvm'][:, category] = binary.decision_function(rows @ scale)
    return result

def lexical_pair(scores, temperatures):
    svm = softmax(scores['svm'] / temperatures['svm'], axis=1)
    nbsvm = softmax(scores['nbsvm'] / temperatures['nbsvm'], axis=1)
    return svm, (svm + nbsvm) / 2

def log_blend(lexical, transformer):
    log_lexical = np.log(np.clip(lexical, 1e-12, None))
    log_transformer = np.log(np.clip(transformer, 1e-12, None))
    return softmax(LEXICAL_WEIGHT * log_lexical + (1 - LEXICAL_WEIGHT) * log_transformer, axis=1)

def blend_pair(scores, temperatures, transformer):
    return tuple(log_blend(lexical, transformer) for lexical in lexical_pair(scores, temperatures))


final_train = train if SMOKE_TEST else drop_conflicts(pd.concat([train, val], ignore_index=True))
print(f'Final fitting rows: {len(final_train):,}')
(test_scores,) = fit_lexical(final_train, [test])
lexical_test = lexical_pair(test_scores, TEMPERATURES)[1]   # the SVM + NB-SVM average used by Lab 12
print(f'Lexical branch done after {(time.time() - NOTEBOOK_START) / 60:.1f} minutes')

# %% [markdown]
# ## 3. Train the nine final-fit classifiers (Labs 10 and 14)
#
# Seeds 42 and 43 train for three epochs; seed 44 trains for two epochs using a three-epoch learning-rate schedule. Seeds 45–50 train for three epochs. Each model starts from the adapted encoder, and their test probabilities receive equal weight.

# %%
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, get_linear_schedule_with_warmup

ACCELERATOR = 'cuda'
combined = final_train
assert ACCELERATOR in ('auto', 'cuda', 'tpu'), 'ACCELERATOR must be auto, cuda, or tpu.'
use_tpu = False
if ACCELERATOR == 'cuda' or (ACCELERATOR == 'auto' and torch.cuda.is_available()):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Select a Kaggle GPU or change ACCELERATOR.')
    device = torch.device('cuda')
else:
    try:
        import torch_xla
        import torch_xla.core.xla_model as xm
        import torch_xla.runtime as xr
        # A Kaggle TPU runtime supplies PJRT configuration. Do not silently use XLA CPU.
        device = torch_xla.device() if hasattr(torch_xla, 'device') else xm.xla_device()
        if xr.device_type() != 'TPU':
            raise RuntimeError(f'XLA hardware is {xr.device_type()}, not TPU')
        use_tpu = True
    except Exception as exc:
        raise RuntimeError('TPU unavailable or torch_xla is missing/incompatible. Select a Kaggle TPU with a matching PyTorch/XLA installation, or use a GPU.') from exc
if DAPT_MODEL_DIR is None:
    DAPT_MODEL_DIR=unique_folder([p for p in find_files('config.json') if p.parent.name=='MARBERTv2-dapt'],'Lab 4 DAPT model')
DAPT_MODEL_DIR=str(DAPT_MODEL_DIR)
print('DAPT model:',DAPT_MODEL_DIR,'| accelerator:', 'TPU (one XLA device)' if use_tpu else torch.cuda.get_device_name())
tokenizer=AutoTokenizer.from_pretrained(DAPT_MODEL_DIR)

class QuestionDataset(Dataset):
    def __init__(self,texts,labels=None):
        self.enc=tokenizer(list(texts),truncation=True,max_length=128)
        self.labels=None if labels is None else list(labels)
    def __len__(self): return len(self.enc['input_ids'])
    def __getitem__(self,i):
        item={k:v[i] for k,v in self.enc.items()}
        if self.labels is not None: item['labels']=int(self.labels[i])
        return item

def make_loader(df,labels=False,shuffle=False,batch_size=32):
    ds=QuestionDataset(df['text'],df['label'] if labels else None)
    # TPU uses a fixed sequence length to avoid recompiling for each batch length.
    collate=DataCollatorWithPadding(tokenizer,padding='max_length' if use_tpu else True,
                                    max_length=128 if use_tpu else None)
    return DataLoader(ds,batch_size=batch_size,shuffle=shuffle,collate_fn=collate)

def predict(model,batches):
    model.eval();out=[]
    with torch.no_grad():
        for batch in batches:
            inputs={k:v.to(device) for k,v in batch.items() if k!='labels'}
            with torch.autocast(device_type='xla' if use_tpu else 'cuda', dtype=torch.bfloat16 if use_tpu else torch.float16):
                logits=model(**inputs).logits
            out.append(torch.softmax(logits.float(),dim=-1).cpu().numpy())
    return np.concatenate(out)

def train_seed(seed,epochs,schedule_epochs):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if use_tpu: xm.set_rng_state(seed, device=device)
    else: torch.cuda.manual_seed_all(seed)
    training=make_loader(combined,labels=True,shuffle=True)
    testing=make_loader(test,batch_size=64)
    model=AutoModelForSequenceClassification.from_pretrained(DAPT_MODEL_DIR,num_labels=NUM_LABELS).to(device)
    decay=[];no_decay=[]
    for name,p in model.named_parameters():
        (no_decay if name.endswith('bias') or 'LayerNorm' in name else decay).append(p)
    optimizer=torch.optim.AdamW([{'params':decay,'weight_decay':.01},
                                  {'params':no_decay,'weight_decay':0.0}],lr=3e-5)
    total_updates=len(training)*schedule_epochs
    scheduler=get_linear_schedule_with_warmup(optimizer,int(.1*total_updates),total_updates)
    scaler=None if use_tpu else torch.amp.GradScaler('cuda')
    loss_fn=torch.nn.CrossEntropyLoss(label_smoothing=.1)
    history=[]
    for epoch in range(1,epochs+1):
        model.train();total=0.0;start=time.perf_counter()
        for batch in training:
            labels=batch.pop('labels').to(device)
            inputs={k:v.to(device) for k,v in batch.items()}
            optimizer.zero_grad()
            with torch.autocast(device_type='xla' if use_tpu else 'cuda', dtype=torch.bfloat16 if use_tpu else torch.float16):
                logits=model(**inputs).logits
            loss=loss_fn(logits.float(),labels)
            if use_tpu:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                # With one TPU device no distributed gradient reduction is needed.
                xm.optimizer_step(optimizer, barrier=True)
            else:
                scaler.scale(loss).backward();scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                scaler.step(optimizer);scaler.update()
            scheduler.step()
            total+=loss.item()
        row={'seed':seed,'epoch':epoch,'loss':total/len(training),'minutes':(time.perf_counter()-start)/60}
        history.append(row);print(row,flush=True)
    probs=predict(model,testing)
    del model,optimizer,scheduler,scaler
    gc.collect()
    if not use_tpu: torch.cuda.empty_cache()
    return probs,history

seed_predictions=[];all_history=[]
schedule=[(42,1,1)] if SMOKE_TEST else [(42,3,3),(43,3,3),(44,2,3)] + [(seed,3,3) for seed in range(45,51)]
for seed,epochs,schedule_epochs in schedule:
    print('Training seed',seed,'| epochs',epochs,'| schedule',schedule_epochs,flush=True)
    probs,history=train_seed(seed,epochs,schedule_epochs)
    np.save(OUT_DIR/f'combined_dapt_s{seed}_test_probs{SUFFIX}.npy',probs)
    pd.DataFrame(history).to_csv(OUT_DIR/f'combined_dapt_s{seed}_history{SUFFIX}.csv',index=False)
    seed_predictions.append(probs);all_history.extend(history)
print(pd.DataFrame(all_history).round(4))
dapt_test=np.mean(seed_predictions,axis=0)
np.save(OUT_DIR/f'combined_dapt_seed_average_test_probs{SUFFIX}.npy',dapt_test)

# %% [markdown]
# ## 4. Blend and save the submission
#
# Average the temperature-scaled SVM and NB-SVM probabilities, then combine them with the mean transformer probabilities using the fixed log-space lexical weight of 0.30.

# %%
assert LABEL_IDS == list(range(NUM_LABELS)), 'Probability columns must match numeric category IDs.'
assert len(seed_predictions) == (1 if SMOKE_TEST else 9), 'The full submission requires all nine seeds.'
blend = log_blend(lexical_test, dapt_test)
assert blend.shape == (len(test), NUM_LABELS) and np.isfinite(blend).all()
assert np.allclose(blend.sum(axis=1), 1, atol=1e-4)
submission = pd.DataFrame({'id': test.id, 'category': blend.argmax(axis=1)})
assert submission.id.equals(sample.id) and list(submission.columns) == list(sample.columns)
path = OUT_DIR / f'submission_combined{SUFFIX}.csv'
submission.to_csv(path, index=False, encoding='utf-8-sig')
np.save(OUT_DIR / f'combined_blend_test_probs{SUFFIX}.npy', blend)
print('Saved:', path, '| seeds:', len(seed_predictions), '| rows:', len(submission))

# %% [markdown]
# ## 5. Conclusion
#
# **Conclusion:** _write your own_

