# Nimbus Drive RAG

Ask a question about the documents in a Google Drive folder and get an answer with the file it came from. Nimbus is a local FastAPI app that uses FAISS to find relevant passages and Ollama to answer from them.

**What are the payment terms with Kaveri Logistics?**

```json
{
  "answer": "45 days from the invoice date",
  "sources": ["Edge_Cases/Vendor_Agreement_Scanned.pdf"]
}
```

That response came from the live demo. The agreement is a scanned PDF. Nimbus extracted its text with OCR, indexed it, and cited the original file.

## Get it running

### 1. Install the dependencies

Use Python 3.11+ and [Ollama](https://ollama.com/download). Start the Ollama app or run `ollama serve` in a separate terminal. Then run these commands from the project folder.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull nomic-embed-text
ollama pull llama3.2:3b
```

### 2. Connect Google Drive

1. Enable the [Google Drive API](https://console.cloud.google.com/apis/library/drive.googleapis.com) in a Google Cloud project. In **Google Auth platform**, configure the consent screen and add your Google account as a test user if the app is **External** and in **Testing**.
2. Add the `https://www.googleapis.com/auth/drive.readonly` scope under **Data Access**. Create a **Desktop app** OAuth client under **Clients** and save the downloaded file as `credentials.json` in the project folder. [Google Drive OAuth guide](https://developers.google.com/workspace/drive/api/quickstart/python)
3. Create a Drive folder named `Nimbus_RAG_Test`. Upload the contents of `nimbus_sample_data/drive_upload/` from [the sample ZIP](nimbus_sample_data.zip), keeping its subfolders. For the native Docs test, open `Compliance_Policy.docx` and `Leave_Policy.docx`, choose **File → Save as Google Docs** for each, and move the Word originals to the Bin once the copies are ready.
4. Copy the folder ID from its Drive URL. Run the authorization command, approve access in the browser, and start the API.

```sh
python -m nimbus_rag.drive
export DRIVE_FOLDER_ID='your-drive-folder-id'
python -m uvicorn nimbus_rag.api:app --host 127.0.0.1 --port 8000
```

The authorization command saves `token.json` locally. Run it again if your authorization expires. Both OAuth files and the local index are ignored by Git.

### 3. Sync and ask a question

Open [the interactive API docs](http://127.0.0.1:8000/docs) or run these commands in a second terminal.

```sh
curl --fail-with-body -sS -X POST http://127.0.0.1:8000/sync-drive

curl --fail-with-body -sS http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"query":"What are the payment terms with Kaveri Logistics?"}'
```

`/sync-drive` reports what it indexed, reused, and skipped, including the reason for each skipped file. `/ask` returns an answer and a list of source paths relative to the Drive folder.

For a single file, set `DRIVE_FILE_ID` and unset `DRIVE_FOLDER_ID`. Ollama defaults to `http://127.0.0.1:11434`. Override it with `OLLAMA_URL`, or change models with `OLLAMA_EMBED_MODEL` and `OLLAMA_CHAT_MODEL`. Sync again after changing the embedding model.

### Limit which documents an answer can use

Pass an optional `filters` object to `POST /ask`. This example searches only the archived 2024 refund policy.

```json
{
  "query": "How many days after delivery could a customer request a refund?",
  "filters": {
    "folder_path": "Archive",
    "file_name": "Refund_Policy_2024.pdf"
  }
}
```

`folder_path` matches a Drive-relative folder and its subfolders. `file_name` matches the full filename or Google Doc title. Both are case-insensitive and combine to narrow the search. By default, archived files are available for historical questions or requests scoped to `Archive`. Set `include_archived` to `true` or `false` to override that behavior.

## Verified sample outputs

These results and the scanned agreement example above came from the live-synced Nimbus folder. The table reflects the updated refund policy, the renamed SOP, and both policies after conversion to native Google Docs.

| Question | Answer returned | Source returned |
| --- | --- | --- |
| How many days after delivery can a customer request a refund under the current policy? | `10` | `Policies/Refund_Policy.pdf` |
| How long are customer invoices retained under the compliance policy? | `8 years` | `Policies/Compliance_Policy` |
| How many earned leaves does an intern get? | `6` | `HR/Leave_Policy` |
| What is the deadline for reporting a lost laptop to the IT helpdesk? | `2 hours` | `SOPs/SOP-SEC-014.txt` |
| What is our stock option policy? | `I couldn't find that in the synced documents.` | `[]` |

### Try the incremental sync

1. Sync the original sample folder. The original refund window is **14 days**.
2. In Drive, open **Manage versions → Upload new version** for `Policies/Refund_Policy.pdf` and upload the replacement from `nimbus_sample_data/sync_changes/` in the ZIP. This preserves the Drive file ID.
3. Rename `SOPs/IT_Security_SOP.txt` to `SOP-SEC-014.txt` and move `HR/Leave_Policy` to the Bin. Call `POST /sync-drive` again.

In the live test, the app downloaded and embedded **one** changed file, updated **one** citation path, and removed **one** policy from search. The refund answer changed to **10 days**, the SOP citation used its new name, and the leave question returned an empty source list. A repeat sync downloaded and embedded **zero** files. The leave answer in the table comes from a native Google Docs copy added to the folder later.

## How it works

1. **Fetch files from Drive.** The [Drive connector](nimbus_rag/drive.py) uses OAuth to walk the folder tree, export native Google Docs, and download PDFs, text, and Word files.
2. **Prepare searchable passages.** [Document processing](nimbus_rag/documents.py) extracts and chunks text, using PDFium and RapidOCR on scanned pages. [Ollama](nimbus_rag/models.py) embeds each passage. [SQLite](nimbus_rag/index.py) stores the text, vectors, and source paths so subsequent syncs can reuse unchanged files.
3. **Find relevant passages.** Ollama embeds the question, and [FAISS](nimbus_rag/search.py) ranks stored passages by cosine similarity.
4. **Answer with sources.** Ollama answers using the retrieved passages. [The API](nimbus_rag/api.py) maps the cited passages back to their original file paths.

The [async ingestion pipeline](nimbus_rag/ingestion.py) processes up to four changed files at a time. A dedicated worker handles blocking Drive requests while parsing and async embedding requests overlap. Queries can use the previous index during a sync, and SQLite publishes the replacement snapshot in one transaction.

This is a single-user local app. Search uses the documents visible to the Google account that authorized the sync.

## Run the tests

With Ollama running and both models installed, run:

```sh
python -m unittest discover -s tests -v
```

The tests simulate Drive responses using the bundled files and run the actual parsing, OCR, FAISS search, and answer generation. They cover native Docs export, incremental edits, metadata filters, source citations, and overlapping ingestion stages.
