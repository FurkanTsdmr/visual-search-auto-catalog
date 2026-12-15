.PHONY: setup data index train app test lint

setup:
	pip install -r requirements.txt

data:
	python scripts/download_data.py
	python scripts/preprocess.py

index:
	python scripts/build_index.py

train:
	python scripts/train_classifier.py

app:
	streamlit run app/streamlit_app.py

test:
	pytest -q

lint:
	ruff check .
