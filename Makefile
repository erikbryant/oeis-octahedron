octahedron_walks.pdf: octahedron_walks.tex
	latexmk -lualatex -interaction=nonstopmode -halt-on-error $<
	rm -f octahedron_walks.aux octahedron_walks.fdb_latexmk octahedron_walks.fls
	rm -f octahedron_walks.log octahedron_walks.out

.PHONY: test
test:
	python3 verify.py

.PHONY: clean
clean:
	latexmk -C octahedron_walks.tex
