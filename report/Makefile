MAIN = main
LATEX = pdflatex

.PHONY: all clean figures

all: figures pdf

figures:
	cd .. && uv run python -m aiiq.report_figures

pdf: $(MAIN).tex
	$(LATEX) -interaction=nonstopmode $(MAIN).tex
	$(LATEX) -interaction=nonstopmode $(MAIN).tex
	cp $(MAIN).pdf ../output/AI_Benchmark_Positive_Manifold_Report.pdf

clean:
	rm -f $(MAIN).aux $(MAIN).log $(MAIN).out $(MAIN).pdf