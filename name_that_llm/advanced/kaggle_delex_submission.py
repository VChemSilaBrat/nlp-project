"""Classical Kaggle submission: lexical/delexicalized LR and two CatBoost models."""
import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd

from types import SimpleNamespace

import re
from collections import Counter

def extract_features(text):

    words = re.findall(r"\b\w+\b", text.lower())
    sentences = [
        s for s in re.split(r'[.!?]+', text)
        if s.strip()
    ]

    n_words = max(len(words), 1)
    n_chars = max(len(text), 1)

    word_lengths = [len(w) for w in words]
    sentence_lengths = [len(s.split()) for s in sentences]

    counts = Counter(words)

    features = {
        # Length
        'n_chars': len(text),
        'n_words': len(words),
        'n_sentences': len(sentences),

        # Word structure
        'mean_word_length': np.mean(word_lengths),
        'std_word_length': np.std(word_lengths),
        'long_word_ratio': sum(len(w) >= 8 for w in words) / n_words,

        # Sentence structure
        'mean_sentence_length': np.mean(sentence_lengths),
        'std_sentence_length': np.std(sentence_lengths),

        # Vocabulary
        'unique_word_ratio': len(counts) / n_words,
        'hapax_ratio': sum(v == 1 for v in counts.values()) / n_words,

        # Formatting
        'newline_ratio': text.count('\n') / n_chars,
        'uppercase_ratio': sum(c.isupper() for c in text) / n_chars,
        'digit_ratio': sum(c.isdigit() for c in text) / n_chars,
    }

    # Punctuation
    for char in [',', '.', ':', ';', '!', '?', '—', '–',
                 '-', "'", '"', '’', '“', '”', '(', ')',
                 '*', '#', '/']:

        features[f'punct_{char}'] = text.count(char) / n_chars

    # Discourse markers and function words
    for word in [
        'however', 'ultimately', 'furthermore',
        'moreover', 'therefore', 'additionally',
        'also', 'while', 'because', 'rather',
        'particularly', 'especially', 'indeed',
        'finally', 'thus', 'yet', 'not',
        'but', 'and', 'which', 'that',
        'the', 'a', 'an', 'of', 'to',
        'in', 'by', 'with', 'through'
    ]:

        features[f'word_{word}'] = counts[word] / n_words

    return features



patterns = {
    'not_but': r'\bnot\b[^.!?;\n]{1,140}?\bbut\b',
    'not_just': r'\bnot\s+(?:just|only|merely|simply)\b[^.!?;\n]{1,140}?(?:\bbut\b|[—–])',
    'rather_than': r'\brather than\b',
    'instead_of': r'\binstead of\b',
    'concession_open': r'^(?:although|though|even though|while|whereas)\b',
    'negative_inversion': r'^(?:not only|never|rarely|seldom|only then|only later)\s+(?:do|does|did|is|are|was|were|has|have|had|can|could|will|would|should)\b',
    'it_cleft_candidate': r'^it\s+(?:is|was|[’\']s)\s+[^.!?;]{1,90}?\s+(?:that|who)\b',
    'what_cleft_candidate': r'^what\s+[^.!?;]{1,100}?\s+(?:is|was)\b',
    'ing_open_candidate': r'^\w+ing\b[^.!?;]{1,100}?,',
    'hedging': r'\b(?:perhaps|possibly|arguably|may|might|could|tends to|likely|in part)\b',
    'reformulation': r'\b(?:in other words|that is to say|put differently)\b',
    'example_marker': r'\b(?:for example|for instance|consider the case)\b',
    'conclusion_marker': r'\b(?:ultimately|in summary|in conclusion|to sum up|the bottom line|in short|overall)\b',
    'emphasis': r'\b(?:more importantly|crucially|it is important to note|the key (?:point|is))\b',
    'ordinal_marker': r'^(?:first(?:ly)?|second(?:ly)?|third(?:ly)?|finally)\b',
}
compiled = {k: re.compile(v,re.I) for k,v in patterns.items()}
word_re = re.compile(r"\b[\w]+(?:['’][\w]+)*\b")
bullet_re = re.compile(r'^\s*(?:[-*+•]|\d{1,2}[.)])\s+\S')
# High-precision-ish surface candidate: three short comma-separated spans ending in and/or.
# This counts comma coordination, not syntactic parallelism; manual audit is essential.
coord_re = re.compile(r'\b[^,;.!?\n]{1,70},\s*[^,;.!?\n]{1,70},\s*(?:and|or)\s+[^,;.!?\n]{1,70}', re.I)

def sentences(t):
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+',t) if s.strip()]

def cv(values):
    return float(np.std(values)/np.mean(values)) if values and np.mean(values)>0 else 0.

def extract(t):
    sents=sentences(t); words=word_re.findall(t); nw=max(len(words),1)
    paras=[p for p in re.split(r'\n\s*\n',t.strip()) if p.strip()]
    lengths=[len(word_re.findall(s)) for s in sents]
    plens=[len(word_re.findall(p)) for p in paras]
    f={'n_words':nw,'n_sentences':len(sents),'n_paragraphs':len(paras),
       'sentence_length_cv':cv(lengths),'paragraph_length_cv':cv(plens),
       'mean_sentence_words':float(np.mean(lengths)) if lengths else 0,
       'question_rate':100*t.count('?')/nw,
       'first_sentence_fraction':lengths[0]/nw if lengths else 0,
       'last_sentence_fraction':lengths[-1]/nw if lengths else 0}
    audit=[]
    for key,pat in compiled.items():
        hits=[(i,m.group(),s) for i,s in enumerate(sents) for m in pat.finditer(s)]
        f[key]=100*len(hits)/nw
        for i,m,s in hits: audit.append((key,i,m,s))
    hits=[(i,m.group(),s) for i,s in enumerate(sents) for m in coord_re.finditer(s)]
    f['comma_three_candidate']=100*len(hits)/nw
    for i,m,s in hits: audit.append(('comma_three_candidate',i,m,s))
    runs=[]; run=[]
    for line in t.splitlines()+['']:
        if bullet_re.match(line): run.append(line)
        elif run:
            if len(run)>=2: runs.append(run)
            run=[]
    f['list_runs']=len(runs); f['list_three_runs']=sum(len(r)==3 for r in runs)
    f['has_list']=int(bool(runs))
    for r in runs: audit.append(('formal_list',-1,str(len(r)),'\n'.join(r)))
    starts=[tuple(w.lower() for w in word_re.findall(s)[:2]) for s in sents]
    f['adjacent_same_start']=sum(a==b and len(a)==2 for a,b in zip(starts,starts[1:]))/max(len(starts)-1,1)
    return f,audit


from collections import Counter
from difflib import SequenceMatcher

def rate(n, den):
    return 100 * n / max(den, 1)

def coord_heads(head):
    result = [head]
    for child in head.children:
        if child.dep_ == 'conj':
            result.extend(coord_heads(child))
    return result

def syntax(doc, row):
    tokens = [t for t in doc if not t.is_space and not t.is_punct]
    sentences = list(doc.sents)
    seq = [[t.pos_ for t in s if not t.is_space and not t.is_punct] for s in sentences]
    lengths = np.array([len(s) for s in seq if s], dtype=float)
    n = len(tokens)
    deps = Counter(t.dep_ for t in tokens)
    pos = Counter(t.pos_ for t in tokens)
    f = {f'pos_{k}':rate(pos[k],n) for k in ['NOUN','PROPN','VERB','AUX','ADJ','ADV','PRON','DET','ADP','CCONJ','SCONJ','PART','NUM','INTJ','X']}
    f.update({f'dep_{k}':rate(deps[k],n) for k in ['advcl','relcl','ccomp','xcomp','acl','conj','nsubjpass','auxpass','mark','appos','amod','advmod','neg','csubj']})
    f['mean_dependency_depth'] = np.mean([len(list(t.ancestors)) for t in tokens]) if n else 0
    f['mean_dependency_distance'] = np.mean([abs(t.i-t.head.i) for t in tokens]) if n else 0
    f['gerund_rate'] = rate(sum(t.tag_=='VBG' for t in tokens),n)
    f['infinitive_rate'] = rate(sum(t.morph.get('VerbForm')==['Inf'] for t in tokens),n)
    f['mean_sentence_max_depth'] = np.mean([max((len(list(t.ancestors)) for t in s),default=0) for s in sentences]) if sentences else 0
    pairs = [(a,b) for a,b in zip(seq,seq[1:]) if a and b]
    f['adjacent_pos_similarity'] = np.mean([SequenceMatcher(None,a,b,autojunk=False).ratio() for a,b in pairs]) if pairs else 0
    f['adjacent_pos_prefix'] = np.mean([a[:3]==b[:3] for a,b in pairs]) if pairs else 0
    f['sentence_template_unique_ratio'] = len(set(map(tuple,seq)))/max(len(seq),1)
    r = {'rhythm_n_sentences':len(lengths), 'rhythm_mean_length':float(lengths.mean()) if len(lengths) else 0,
         'rhythm_cv':float(lengths.std()/max(lengths.mean(),1)) if len(lengths) else 0,
         'rhythm_first_relative':float(lengths[0]/max(lengths.mean(),1)) if len(lengths) else 0,
         'rhythm_last_relative':float(lengths[-1]/max(lengths.mean(),1)) if len(lengths) else 0,
         'rhythm_slope':float(np.polyfit(np.linspace(0,1,len(lengths)),lengths/max(lengths.mean(),1),1)[0]) if len(lengths)>1 else 0,
         'rhythm_mean_jump':float(np.abs(np.diff(lengths)).mean()/max(lengths.mean(),1)) if len(lengths)>1 else 0,
         'rhythm_alternation':float(np.mean(np.diff(lengths)[:-1]*np.diff(lengths)[1:]<0)) if len(lengths)>2 else 0}
    groups=[]
    for t in tokens:
        if t.dep_=='conj' or not any(c.dep_=='conj' for c in t.children): continue
        heads=sorted(coord_heads(t),key=lambda x:x.i)
        k=len(heads)
        if k<2: continue
        same_pos=len({h.pos_ for h in heads})==1
        groups.append({'id':row.id,'prompt_id':row.prompt_id,'model':row.model,'size':k,'same_pos':same_pos,'heads':' | '.join(h.text for h in heads),'head_pos':' | '.join(h.pos_ for h in heads),'sentence':t.sent.text})
    f['coord_rate']=rate(len(groups),n)
    for k in [2,3,4]: f[f'coord_{k}_rate']=rate(sum(g['size']==k for g in groups),n)
    f['coord_5plus_rate']=rate(sum(g['size']>=5 for g in groups),n)
    f['coord_three_share']=sum(g['size']==3 for g in groups)/max(len(groups),1)
    f['coord_three_parallel_rate']=rate(sum(g['size']==3 and g['same_pos'] for g in groups),n)
    def representation(fn):
        return ' SENTBOUNDARY '.join(' '.join(fn(t) for t in s if not t.is_space and not t.is_punct) for s in sentences)
    return f,r,groups,representation(lambda t:t.pos_),representation(lambda t:t.dep_),representation(lambda t:t.pos_+'_'+t.dep_)


OLD_COLUMNS = ['old_n_chars', 'old_n_words', 'old_n_sentences', 'old_mean_word_length', 'old_std_word_length', 'old_long_word_ratio', 'old_mean_sentence_length', 'old_std_sentence_length', 'old_unique_word_ratio', 'old_hapax_ratio', 'old_newline_ratio', 'old_uppercase_ratio', 'old_digit_ratio', 'old_punct_,', 'old_punct_.', 'old_punct_:', 'old_punct_;', 'old_punct_!', 'old_punct_?', 'old_punct_—', 'old_punct_–', 'old_punct_-', "old_punct_'", 'old_punct_"', 'old_punct_’', 'old_punct_“', 'old_punct_”', 'old_punct_(', 'old_punct_)', 'old_punct_*', 'old_punct_#', 'old_punct_/', 'old_word_however', 'old_word_ultimately', 'old_word_furthermore', 'old_word_moreover', 'old_word_therefore', 'old_word_additionally', 'old_word_also', 'old_word_while', 'old_word_because', 'old_word_rather', 'old_word_particularly', 'old_word_especially', 'old_word_indeed', 'old_word_finally', 'old_word_thus', 'old_word_yet', 'old_word_not', 'old_word_but', 'old_word_and', 'old_word_which', 'old_word_that', 'old_word_the', 'old_word_a', 'old_word_an', 'old_word_of', 'old_word_to', 'old_word_in', 'old_word_by', 'old_word_with', 'old_word_through']
EXTENDED_COLUMNS = ['old_n_chars', 'old_n_words', 'old_n_sentences', 'old_mean_word_length', 'old_std_word_length', 'old_long_word_ratio', 'old_mean_sentence_length', 'old_std_sentence_length', 'old_unique_word_ratio', 'old_hapax_ratio', 'old_newline_ratio', 'old_uppercase_ratio', 'old_digit_ratio', 'old_punct_,', 'old_punct_.', 'old_punct_:', 'old_punct_;', 'old_punct_!', 'old_punct_?', 'old_punct_—', 'old_punct_–', 'old_punct_-', "old_punct_'", 'old_punct_"', 'old_punct_’', 'old_punct_“', 'old_punct_”', 'old_punct_(', 'old_punct_)', 'old_punct_*', 'old_punct_#', 'old_punct_/', 'old_word_however', 'old_word_ultimately', 'old_word_furthermore', 'old_word_moreover', 'old_word_therefore', 'old_word_additionally', 'old_word_also', 'old_word_while', 'old_word_because', 'old_word_rather', 'old_word_particularly', 'old_word_especially', 'old_word_indeed', 'old_word_finally', 'old_word_thus', 'old_word_yet', 'old_word_not', 'old_word_but', 'old_word_and', 'old_word_which', 'old_word_that', 'old_word_the', 'old_word_a', 'old_word_an', 'old_word_of', 'old_word_to', 'old_word_in', 'old_word_by', 'old_word_with', 'old_word_through', 'n_words', 'n_sentences', 'n_paragraphs', 'sentence_length_cv', 'paragraph_length_cv', 'mean_sentence_words', 'question_rate', 'first_sentence_fraction', 'last_sentence_fraction', 'not_but', 'not_just', 'rather_than', 'instead_of', 'concession_open', 'negative_inversion', 'it_cleft_candidate', 'what_cleft_candidate', 'ing_open_candidate', 'hedging', 'reformulation', 'example_marker', 'conclusion_marker', 'emphasis', 'ordinal_marker', 'comma_three_candidate', 'list_runs', 'list_three_runs', 'has_list', 'adjacent_same_start', 'pos_NOUN', 'pos_PROPN', 'pos_VERB', 'pos_AUX', 'pos_ADJ', 'pos_ADV', 'pos_PRON', 'pos_DET', 'pos_ADP', 'pos_CCONJ', 'pos_SCONJ', 'pos_PART', 'pos_NUM', 'pos_INTJ', 'pos_X', 'dep_advcl', 'dep_relcl', 'dep_ccomp', 'dep_xcomp', 'dep_acl', 'dep_conj', 'dep_nsubjpass', 'dep_auxpass', 'dep_mark', 'dep_appos', 'dep_amod', 'dep_advmod', 'dep_neg', 'dep_csubj', 'mean_dependency_depth', 'mean_dependency_distance', 'gerund_rate', 'infinitive_rate', 'mean_sentence_max_depth', 'adjacent_pos_similarity', 'adjacent_pos_prefix', 'sentence_template_unique_ratio', 'coord_rate', 'coord_2_rate', 'coord_3_rate', 'coord_4_rate', 'coord_5plus_rate', 'coord_three_share', 'coord_three_parallel_rate', 'rhythm_n_sentences', 'rhythm_mean_length', 'rhythm_cv', 'rhythm_first_relative', 'rhythm_last_relative', 'rhythm_slope', 'rhythm_mean_jump', 'rhythm_alternation', 'sem_adjacent_similarity', 'sem_first_last_similarity', 'sem_all_pair_similarity', 'sem_max_previous_second', 'sem_max_previous_third', 'sem_max_previous_fourth']


def make_features(texts, parser, segmenter, encoder):
    texts = list(texts)
    old = pd.DataFrame([extract_features(t) for t in texts]).add_prefix('old_')
    surface = pd.DataFrame([extract(t)[0] for t in texts])
    srows, rrows = [], []
    for i, doc in enumerate(parser.pipe(texts, batch_size=32)):
        f,r,_,_,_,_ = syntax(doc, SimpleNamespace(id=str(i), prompt_id='', model=''))
        srows.append(f); rrows.append(r)
    S = pd.DataFrame(srows).fillna(0)
    R = pd.DataFrame(rrows).fillna(0)
    segmented = [[s.text.strip() for s in doc.sents if s.text.strip()] for doc in segmenter.pipe(texts, batch_size=128)]
    flat = [s for ss in segmented for s in ss]
    emb = encoder.encode(flat, batch_size=64, normalize_embeddings=True, show_progress_bar=True) if flat else np.empty((0,384))
    rows=[]; start=0
    for ss in segmented:
        k=len(ss); e=emb[start:start+k]; start+=k
        sim=e @ e.T; tri=np.triu_indices(k,1)
        rows.append(dict(adjacent_similarity=float(np.diag(sim,1).mean()) if k>1 else np.nan,
               first_last_similarity=float(sim[0,-1]) if k>1 else np.nan,
               all_pair_similarity=float(sim[tri].mean()) if k>1 else np.nan,
               max_previous_second=float(sim[1,0]) if k>1 else np.nan,
               max_previous_third=float(sim[2,:2].max()) if k>2 else np.nan,
               max_previous_fourth=float(sim[3,:3].max()) if k>3 else np.nan))
    sem=pd.DataFrame(rows).add_prefix('sem_')
    X=pd.concat([old,surface,S,R,sem],axis=1).replace([np.inf,-np.inf],np.nan)
    assert X.columns.is_unique and set(X.columns)==set(EXTENDED_COLUMNS), (set(X.columns)-set(EXTENDED_COLUMNS),set(EXTENDED_COLUMNS)-set(X.columns))
    return X[EXTENDED_COLUMNS]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--train', type=Path, required=True)
    cli.add_argument('--test', type=Path, required=True)
    cli.add_argument('--weights', type=Path, required=True, help='Directory containing spacy_parser and minilm_encoder')
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import spacy
    import torch
    from sentence_transformers import SentenceTransformer
    train = pd.read_csv(args.train, dtype={'id': str})
    test = pd.read_csv(args.test, dtype={'id': str})
    train['text'] = train['text'].fillna('').astype(str)
    test['text'] = test['text'].fillna('').astype(str)
    root = args.weights
    parser = spacy.load(root/'spacy_parser', disable=['ner'])
    assert parser.meta['version'] == '3.8.0', parser.meta['version']
    encoder = SentenceTransformer(str(root/'minilm_encoder'), local_files_only=True, device='cuda' if torch.cuda.is_available() else 'cpu')
    segmenter = spacy.blank('en')
    segmenter.add_pipe('sentencizer')

    X_train = make_features(train.text, parser, segmenter, encoder)
    X_test = make_features(test.text, parser, segmenter, encoder)
    assert X_train.shape==(len(train),149) and X_test.shape==(len(test),149)
    print('Feature matrices:', X_train.shape, X_test.shape)

    from sklearn.pipeline import FeatureUnion
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from scipy.sparse import hstack
    from threadpoolctl import threadpool_limits

    # Same masking as the validated delexicalized experiment.
    KEEP = {'PRON', 'DET', 'AUX', 'ADP', 'CCONJ', 'SCONJ', 'PART'}
    def delexicalize(doc):
        ts = [t for t in doc if not t.is_space]
        return ' '.join(t.text.lower() if t.pos_ in KEEP or t.is_punct
                        else '@' + t.pos_ for t in ts)

    def make_delex(texts):
        result = [delexicalize(doc) for doc in parser.pipe(texts, batch_size=64)]
        assert len(result) == len(texts)
        return result

    def lexical_vectorizer():
        return FeatureUnion([(a, TfidfVectorizer(analyzer=a, ngram_range=g,
                             min_df=2, lowercase=False, sublinear_tf=True))
                             for a, g in [('word', (1, 2)), ('char', (2, 5))]])

    def tag_vectorizer():
        return TfidfVectorizer(tokenizer=str.split, token_pattern=None,
                               lowercase=False, ngram_range=(1, 5),
                               min_df=2, sublinear_tf=True)

    def combine_text_features(a, b):
        return hstack([a, .5 * b], format='csr')

    def make_text_model():
        return LogisticRegression(C=5, max_iter=1000, random_state=42)

    train_delex = make_delex(train.text)
    test_delex = make_delex(test.text)
    assert all(s.strip() for s in train_delex), 'Empty training representation'

    lexical = lexical_vectorizer()
    tags = tag_vectorizer()
    A = combine_text_features(lexical.fit_transform(train.text), tags.fit_transform(train_delex))
    B = combine_text_features(lexical.transform(test.text), tags.transform(test_delex))
    assert A.shape[0] == len(train) and B.shape == (len(test), A.shape[1])
    assert np.isfinite(A.data).all() and np.isfinite(B.data).all()
    print('Text feature matrices:', A.shape, B.shape)
    final_tfidf = make_text_model()
    with threadpool_limits(limits=4):
        final_tfidf.fit(A, train.model)
    del A
    print('Lexical + delexicalized TF-IDF trained')
    from catboost import CatBoostClassifier

    def train_numeric(columns):
        columns=[c for c in columns if X_train[c].nunique(dropna=False)>1]
        model=CatBoostClassifier(iterations=500,depth=5,learning_rate=0.05,loss_function='MultiClass',random_seed=42,verbose=False,allow_writing_files=False,thread_count=4)
        model.fit(X_train[columns],train.model)
        return model,columns
    old_model,old_cols=train_numeric(OLD_COLUMNS)
    extended_model,extended_cols=train_numeric(EXTENDED_COLUMNS)
    print('Both CatBoost models trained')

    labels=np.array(sorted(train.model.unique()))
    def align(model,X):
        assert set(model.classes_)==set(labels)
        p=model.predict_proba(X)[:,[list(model.classes_).index(l) for l in labels]]
        assert np.isfinite(p).all() and np.allclose(p.sum(axis=1),1)
        return p
    p_text=align(final_tfidf,B)
    p_old=align(old_model,X_test[old_cols])
    p_extended=align(extended_model,X_test[extended_cols])
    # Preserve the previous Kaggle recipe, then add 20% extended CatBoost.
    p_final=0.8*(0.7*p_text+0.3*p_old)+0.2*p_extended
    assert np.isfinite(p_final).all() and np.allclose(p_final.sum(axis=1),1)
    submission=pd.DataFrame({'id':test.id.to_numpy(),'model':labels[p_final.argmax(axis=1)]})
    assert len(submission)==len(test) and submission.id.is_unique
    assert submission.model.isin(labels).all()
    # The previous successful submission notebook wrote parquet, not CSV.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_parquet(args.output,index=False)

    print('Submission ready:',submission.shape)

if __name__ == "__main__":
    main()
