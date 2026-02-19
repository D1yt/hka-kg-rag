# Hybride Wissensintegration in RAG-Systemen durch Knowledge-Graphs

## HKA Social Collaboration & Knowledge Management Kurs

Proof-of-Concept für eine hybride RAG-Pipeline.

## Quick Start

### Installation

Zuerst UV in die globale Python-Installation installieren:

```bash
# Auf macOS und Linux.
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```bash
# Auf Windows.
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Dann UV verwenden, um alle Abhängigkeiten zu installieren und eine virtuelle Umgebung zu erstellen (nach der Installation möglicherweise die IDE neu starten):

```bash
uv sync
```

### Entwicklung

Für Git-Contributors: Die Hooks der Pakete `nbdev` und `nbstripout` initialisieren, um Merge-Konflikte bei der Arbeit mit Notebooks zu vermeiden:

```bash
nbdev_install_hooks

nbstripout --install --attributes .gitattributes
git config filter.nbstripout.clean "$(git config --get filter.nbstripout.clean) --keep-output"
git config diff.ipynb.textconv "$(git config --get diff.ipynb.textconv) --keep-output"

git add --renormalize .
```

Um die nbdev-Hooks und nbstripout-Filter zu entfernen, folgende Befehle verwenden:

```bash
nbstripout --uninstall --attributes .gitattributes

git attribute *.ipynb -merge
git config --local --unset include.path
# ACHTUNG: Hiermit werden ALLE post-merge Hooks gelöscht.
# Falls eigene Hooks vorhanden sind, die Datei stattdessen bearbeiten.
rm .git/hooks/post-merge
```

## Was das Projekt macht

Dieses Projekt implementiert und vergleicht zwei verschiedene RAG-Ansätze (Retrieval-Augmented Generation):

1. **Einfaches RAG**: Dokumente werden in Textabschnitte (Chunks) aufgeteilt, in Vektorembeddings umgewandelt und in einer Vektordatenbank (ChromaDB) gespeichert. Bei einer Anfrage werden semantisch ähnliche Abschnitte abgerufen und für eine Antwortgenerierung bereitgestellt.
2. **Knowledge Graph-erweitertes RAG (KG-RAG)**: Kombination aus Vektorieller Suche und Knowledge-Graph-Traversierung. Aus den Dokumenten werden Entitäten und Beziehungen extrahiert und in einem Wissensgraph (NetworkX) gespeichert. Bei einer Anfrage werden zusätzlich zu den Vektorergebnissen relevante Graph-Verbindungen und Entitäten genutzt, um den Kontext zu erweitern.

Das Jupyter Notebook `notebooks/submission.ipynb` demonstriert beide Systeme anhand einer Sammlung von KI/ML-Fachdokumenten, sowie irrelevanten Dokumenten, evaluiert die Ergebnisse und vergleicht die Ansätze anhand quantitativer Metriken.

## Projektstruktur

```
src/
  rag_system.py        # Einfaches RAG-System (Vektorieller Ansatz)
  knowledge_graph.py   # Knowledge-Graph-Konstruktion und -Verwaltung
  kg_rag_system.py     # Knowledge Graph-erweitertes RAG-System
  evaluation.py        # Evaluierungsframework zum Systemvergleich
  sample_data.py       # Beispieldokumente und Testanfragen
  __init__.py
notebooks/
  submission.ipynb     # Hauptnotebook: Demo, Evaluierung und Vergleich
```

## Technologien

| Paket                                                                         | Verwendung                                        |
| ----------------------------------------------------------------------------- | ------------------------------------------------- |
| [sentence-transformers](https://www.sbert.net/)                                  | Textvektorisierung (Embeddings)                   |
| [ChromaDB](https://www.trychroma.com/)                                           | Vektordatenbank für Dokumentensuche              |
| [LangChain](https://www.langchain.com/)                                          | Text-Splitting (RecursiveCharacterTextSplitter)   |
| [spaCy](https://spacy.io/)                                                       | NLP: Named Entity Recognition, Dependency Parsing |
| [NetworkX](https://networkx.org/)                                                | Erstellung und Traversierung des Knowledge Graphs |
| [pandas](https://pandas.pydata.org/)                                             | Tabellarische Auswertung der Evaluierungsmetriken |
| [matplotlib](https://matplotlib.org/)                                            | Visualisierungen (Diagramme, Graph-Darstellung)   |
| [Jupyter](https://jupyter.org/)                                                  | Interaktives Notebook für Demo und Auswertung    |
| [nbdev](https://nbdev.fast.ai/) / [nbstripout](https://github.com/kynan/nbstripout) | Entwicklungs-Hooks für saubere Notebook-Commits  |
