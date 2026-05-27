# Minimal RAG Support Agent

A lightweight Retrieval-Augmented Generation (RAG) chatbot built to quickly answer questions about a specific company based on their website content.

## Overview

This project was built as a quick pre-interview technical task. The goal was to rapidly prototype an AI-powered assistant that could intelligently answer queries about a specific company using their public website as a knowledge base.

## How It Works

### Two-Part Architecture

1. **Scraper** (`scrape.ipynb`)
   - Uses Playwright to render JavaScript-heavy pages
   - Extracts text content with Trafilatura
   - Discovers URLs via sitemaps, feeds, and crawling
   - Stores content as `.txt` files in `/data` folder

2. **Chat Interface** (`app.py`)
   - Streamlit web app with a conversational UI
   - Indexes scraped documents into a vector store
   - Uses Google Gemini LLM + embeddings for intelligent responses
   - Returns answers with source attribution

## Why the Scraping is Specific

The scraper explicitly targets:

- Sitemaps (structured URL discovery)
- Blog feeds (ensures blog posts are found)
- The `/blog` path (seeded separately since it's content-rich)

This should probably be moved to a normal `.py` file, as having in a notebook leads to some complication and requires workarounds

## Setup

```bash
# Create environment
conda env create -f environment.yml
conda activate minimal_rag_env

# Set up API key
echo "GOOGLE_API_KEY=your_key_here" > .env

# Run scraper (modify BASE_URL in scrape.ipynb first)
jupyter notebook scrape.ipynb

```

## Tech Stack

- **LLM**: Google Gemini 3.1 Flash
- **Embeddings**: Google Gemini Embeddings
- **Indexing**: LlamaIndex VectorStoreIndex
- **Web Scraping**: Trafilatura + Playwright
- **UI**: Streamlit

## Notes

Potential improvements: adding persistent storage, better caching, and error handling, moving scraping into a script.
