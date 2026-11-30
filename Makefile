.PHONY: test coverage

test:
	python3 -m unittest discover -s tests -v

coverage:
	python3 -m coverage erase
	python3 -m coverage run -m unittest discover -s tests -v
	python3 -m coverage report
