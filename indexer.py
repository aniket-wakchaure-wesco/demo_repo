"""
03_create_upload_index.py
Create/update Azure AI Search index and upload embedded chunks.

Usage:
  python scripts/03_create_upload_index.py               # all tracks + types
  python scripts/03_create_upload_index.py --track CPQ
  python scripts/03_create_upload_index.py --track CPQ --type faqs
  python scripts/03_create_upload_index.py --reset    # deletes index first
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
from dotenv import load_dotenv
load_dotenv()

from modules.config import Config, ALL_TRACKS
from modules.indexing.index_manager import IndexManager
from modules.utils.helpers import setup_logger, load_json

logger = setup_logger("03_create_upload_index")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", type=str, default=None)
    parser.add_argument("--type",  type=str, default="all",
                        choices=["all","documents","faqs"])
    parser.add_argument("--reset", action="store_true",
                        help="DANGER: Deletes the entire search index before recreating. "
                             "Required if you changed vector dimensions.")
    args = parser.parse_args()

    mgr = IndexManager()
    
    if args.reset:
        logger.warning("Reset flag detected. Deleting existing index...")
        mgr.delete_index()
        
    mgr.create_index()   # idempotent if dims match, recreates if deleted

    tracks   = [args.track] if args.track else ALL_TRACKS
    suffixes = []
    if args.type in ("all","documents"): suffixes.append("documents")
    if args.type in ("all","faqs"):      suffixes.append("faqs")

    for track_name in tracks:
        for suffix in suffixes:
            path = f"./output/embeddings/{track_name}_{suffix}_embedded.json"
            if not os.path.exists(path):
                logger.warning(f"[{track_name}] Not found: {path} — run 02 first")
                continue

            docs = load_json(path)
            logger.info(f"")
            logger.info(f"{'=' * 60}")
            logger.info(f"[{track_name}] Uploading {len(docs)} {suffix} docs from {path}")
            logger.info(f"{'=' * 60}")

            import time
            start    = time.time()
            uploaded = mgr.upload_documents(docs)
            elapsed  = time.time() - start

            logger.info(f"")
            logger.info(f"[{track_name}] {suffix} upload COMPLETE")
            logger.info(f"  Total docs:     {len(docs)}")
            logger.info(f"  Uploaded:       {uploaded}")
            logger.info(f"  Failed:         {len(docs) - uploaded}")
            logger.info(f"  Time elapsed:   {elapsed:.1f}s")


if __name__ == "__main__":
    main()
