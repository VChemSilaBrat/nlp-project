"""Download public pretrained models into a directory for offline inference."""
import argparse
from pathlib import Path

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    import spacy
    from sentence_transformers import SentenceTransformer
    parser = spacy.load('en_core_web_sm')
    assert parser.meta['version'] == '3.8.0', 'Install en_core_web_sm 3.8.0 first'
    args.output.mkdir(parents=True, exist_ok=True)
    parser.to_disk(args.output/'spacy_parser')
    encoder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')
    encoder.save(str(args.output/'minilm_encoder'))

if __name__ == '__main__':
    main()
