"""
Scraping and downloading raw internet data (CommonCrawl).
We use the CommonCrawl index and cc-downloader tools.
"""
import os
import subprocess
import logging
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

class CommonCrawlDownloader:
    """
    Download WARC/WET files from CommonCrawl for a specific crawl.
    """
    def __init__(self, output_dir: str, crawl_id: str = "CC-MAIN-2024-30"):
        self.output_dir = Path(output_dir)
        self.crawl_id = crawl_id
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def download_wet_files(self, num_files: int = 10, languages: Optional[List[str]] = None):
        """
        Download a subset of WET files (extracted text) using the CommonCrawl index.
        WET files contain plain text of web pages, ideal for pre-training.
        """
        logger.info(f"Downloading {num_files} WET files from {self.crawl_id}")
        # Use the commoncrawl Python library (if installed) or subprocess to aws CLI
        # Here we simulate with a placeholder; in production use `pip install commoncrawl`
        # or `aws s3 cp` with the WET path listing.
        wet_path_list = f"https://data.commoncrawl.org/crawl-data/{self.crawl_id}/wet.paths.gz"
        # Download path listing
        os.system(f"wget {wet_path_list} -O wet.paths.gz")
        os.system("gunzip -f wet.paths.gz")
        with open("wet.paths", "r") as f:
            all_paths = f.read().splitlines()
        selected = all_paths[:num_files]
        for path in selected:
            url = f"https://data.commoncrawl.org/{path}"
            dest = self.output_dir / Path(path).name
            logger.info(f"Downloading {url} to {dest}")
            subprocess.run(["wget", "-q", "-O", str(dest), url], check=True)
        logger.info("Download complete.")

    def download_warc_files(self, num_files: int = 10):
        """Download WARC files (full HTML + response) for later cleaning."""
        warc_path_list = f"https://data.commoncrawl.org/crawl-data/{self.crawl_id}/warc.paths.gz"
        os.system(f"wget {warc_path_list} -O warc.paths.gz")
        os.system("gunzip -f warc.paths.gz")
        with open("warc.paths", "r") as f:
            all_paths = f.read().splitlines()
        selected = all_paths[:num_files]
        for path in selected:
            url = f"https://data.commoncrawl.org/{path}"
            dest = self.output_dir / Path(path).name
            subprocess.run(["wget", "-O", str(dest), url], check=True)