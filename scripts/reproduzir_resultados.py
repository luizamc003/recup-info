# -*- coding: utf-8 -*-
"""Reproduz os números reportados no README a partir do zero.

Roda, em sequência:
  1. os testes rápidos de estrutura do léxico (tests/test_lexicon.py);
  2. os testes de rotulagem com exemplos por categoria e casos ambíguos
     (tests/test_rotulagem.py);
  3. a avaliação do léxico contra data/amostra_para_rotular.jsonl (a amostra
     já rotulada manualmente que acompanha o repositório), imprimindo
     precisão/recall/F1 por categoria e a matriz de confusão.

Não re-roda a rotulagem dos 12 mil exemplos do dataset_treino.jsonl nem o
treino do modelo T5 (ambos caros e não determinísticos o bastante para
"reproduzir" no sentido estrito) — para isso, use src/rotulagem.py e
src/treino.py diretamente.

Uso (a partir da raiz do projeto):
    python scripts/reproduzir_resultados.py
"""
import subprocess
import sys
from pathlib import Path

RAIZ_PROJETO = Path(__file__).resolve().parent.parent


def rodar(descricao, comando):
    print(f"\n{'=' * 70}\n{descricao}\n{'=' * 70}")
    resultado = subprocess.run(comando, cwd=str(RAIZ_PROJETO))
    if resultado.returncode != 0:
        print(f"\n[FALHOU] {descricao}")
        sys.exit(resultado.returncode)


def main():
    python = sys.executable

    rodar(
        "1/3 — Testes estruturais do léxico (rápidos)",
        [python, "-m", "pytest", "tests/test_lexicon.py", "-v"],
    )

    rodar(
        "2/3 — Testes de rotulagem (exemplos por categoria + casos ambíguos)",
        [python, "-m", "pytest", "tests/test_rotulagem.py", "-v"],
    )

    rodar(
        "3/3 — Avaliação do léxico contra a amostra rotulada manualmente",
        [python, "-m", "src.avaliacao", "--input", "data/amostra_para_rotular.jsonl"],
    )

    print("\n" + "=" * 70)
    print("Reprodução concluída. Os números acima devem bater com os do README.")
    print("=" * 70)


if __name__ == "__main__":
    main()
