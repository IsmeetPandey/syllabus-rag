.PHONY: demo test eval serve
demo:
	python3 -m syllabus_rag ask "How does Newton-Raphson find a root?"
	python3 -m syllabus_rag ask "explain the solar system planets"
test:
	python3 -m unittest discover -s tests -v
eval:
	python3 -m syllabus_rag eval
serve:
	python3 -m syllabus_rag serve --port 8000
