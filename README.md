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

```mermaid
flowchart LR
    A["Google Drive"] --> B["Extract text or run OCR"]
    B --> C["Chunk and embed with Ollama"]
    C --> D["SQLite storage"]
    D --> E["FAISS search"]
    Q["Question"] --> R["Embed question with Ollama"]
    R --> E
    E --> F["Ollama answers from selected passages"]
    F --> G["Answer with source paths"]
```

- [Drive connector](nimbus_rag/drive.py) uses OAuth to traverse folders, export native Google Docs as text, and download PDFs, text, and Word files.
- [Document processing](nimbus_rag/documents.py) normalizes and chunks text. Image-only PDF pages use local OCR via PDFium and RapidOCR.
- [Storage](nimbus_rag/index.py) keeps chunks, embeddings, and source metadata in SQLite. Drive content fingerprints let subsequent syncs reuse unchanged embeddings.
- [Search](nimbus_rag/search.py) ranks passages with FAISS cosine similarity. [Ollama](nimbus_rag/models.py) generates an answer from those passages, and [the API](nimbus_rag/api.py) maps the cited excerpts back to source paths.

This is a single-user local app. Search uses the documents visible to the Google account that authorized the sync.

## Run the tests

With Ollama running and both models installed, run:

```sh
python -m unittest discover -s tests -v
```

The tests simulate Drive responses using the bundled files and run the actual parsing, OCR, FAISS search, and answer generation. They cover native Google Docs export, incremental edits, and source citations.
