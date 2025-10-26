
.PHONY: adapter train app ingest embed demo

adapter:
	python app/src/data/mmasd_adapter.py

train:
	python app/train.py

app:
	streamlit run app/streamlit_app.py

ingest:
	python app/src/rag/ingest.py

embed: ingest

demo: adapter train app
