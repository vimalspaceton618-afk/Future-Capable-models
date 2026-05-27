#!/bin/bash
# Download a subset of CommonCrawl WET files
python -c "from src.data.scraping import CommonCrawlDownloader; d=CommonCrawlDownloader('/mnt/data/raw/commoncrawl'); d.download_wet_files(100)"