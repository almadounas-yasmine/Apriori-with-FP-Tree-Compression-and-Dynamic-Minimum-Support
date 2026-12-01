from __future__ import annotations

import argparse
import csv
import itertools
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


def try_parse_float(value: str) -> float | None:
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def detect_numeric_columns(
    rows: list[dict[str, str]],
    fieldnames: list[str],
    ignored_columns: set[str],
) -> set[str]:
    numeric_columns: set[str] = set()
    for column in fieldnames:
        if column in ignored_columns:
            continue
        values = [row[column] for row in rows if row.get(column, "").strip()]
        if values and all(try_parse_float(value) is not None for value in values):
            numeric_columns.add(column)
    return numeric_columns


def quantile_edges(values: list[float], bins: int) -> list[float]:
    if not values or bins < 2:
        return []

    ordered = sorted(values)
    if ordered[0] == ordered[-1]:
        return []

    edges: list[float] = []
    last_edge: float | None = None
    n = len(ordered)

    for index in range(1, bins):
        position = index * (n - 1) / bins
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            edge = ordered[lower]
        else:
            fraction = position - lower
            edge = ordered[lower] + (ordered[upper] - ordered[lower]) * fraction

        if last_edge is None or edge > last_edge:
            edges.append(edge)
            last_edge = edge

    return edges


def build_numeric_bins(
    rows: list[dict[str, str]],
    numeric_columns: set[str],
    bins: int,
) -> dict[str, list[float]]:
    numeric_bins: dict[str, list[float]] = {}
    for column in numeric_columns:
        values = [
            parsed
            for row in rows
            if (parsed := try_parse_float(row.get(column, ""))) is not None
        ]
        numeric_bins[column] = quantile_edges(values, bins)
    return numeric_bins


def format_interval(edges: list[float], value: float) -> str:
    if not edges:
        return "constant"

    index = 0
    while index < len(edges) and value > edges[index]:
        index += 1

    lower = "-inf" if index == 0 else f"{edges[index - 1]:.2f}"
    upper = "+inf" if index == len(edges) else f"{edges[index]:.2f}"
    return f"[{lower},{upper}]"


def load_transactions_from_csv(
    csv_path: Path,
    bins: int,
    ignored_columns: set[str],
) -> tuple[list[list[str]], set[str]]:
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",;|\t")
        reader = csv.DictReader(handle, dialect=dialect)
        rows = list(reader)
        fieldnames = reader.fieldnames or []

    numeric_columns = detect_numeric_columns(rows, fieldnames, ignored_columns)
    numeric_bins = build_numeric_bins(rows, numeric_columns, bins)

    transactions: list[list[str]] = []
    for row in rows:
        transaction: list[str] = []
        for column in fieldnames:
            if column in ignored_columns:
                continue

            raw_value = row.get(column, "").strip()
            if not raw_value:
                continue

            if column in numeric_columns:
                numeric_value = try_parse_float(raw_value)
                if numeric_value is None:
                    continue
                label = format_interval(numeric_bins[column], numeric_value)
                transaction.append(f"{column}={label}")
            else:
                transaction.append(f"{column}={raw_value}")

        if transaction:
            transactions.append(sorted(set(transaction)))

    return transactions, numeric_columns


def singleton_supports(transactions: Iterable[Iterable[str]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for transaction in transactions:
        counts.update(set(transaction))
    return counts


def dynamic_minsup(
    singleton_counts: Counter[str],
    std_factor: float,
    transaction_count: int,
) -> tuple[int, float, float, float]:
    support_values = list(singleton_counts.values())
    if not support_values:
        return 1, 0.0, 0.0, 0.0

    support_ratios = [value / transaction_count for value in support_values]
    median_support_ratio = statistics.median(support_ratios)
    std_support_ratio = (
        statistics.pstdev(support_ratios) if len(support_ratios) > 1 else 0.0
    )
    raw_minsup_ratio = median_support_ratio - (std_factor * std_support_ratio)
    minsup_ratio = max(0.0001, min(1.0, raw_minsup_ratio))
    minsup_count = max(1, min(transaction_count, math.ceil(minsup_ratio * transaction_count)))
    return minsup_count, minsup_ratio, median_support_ratio, std_support_ratio


@dataclass
class FPNode:
    item: str | None
    count: int = 0
    parent: "FPNode | None" = None
    children: dict[str, "FPNode"] = field(default_factory=dict)


@dataclass(frozen=True)
class AssociationRule:
    antecedent: tuple[str, ...]
    consequent: tuple[str, ...]
    support_count: int
    support_ratio: float
    confidence: float
    lift: float


def build_fp_tree(
    transactions: list[list[str]],
    frequent_singletons: dict[str, int],
) -> tuple[FPNode, dict[str, list[FPNode]], Counter[tuple[str, ...]]]:
    root = FPNode(item=None)
    header_table: dict[str, list[FPNode]] = defaultdict(list)
    compressed_transactions: Counter[tuple[str, ...]] = Counter()

    def sort_key(item: str) -> tuple[int, str]:
        return (-frequent_singletons[item], item)

    for transaction in transactions:
        filtered = [item for item in transaction if item in frequent_singletons]
        if not filtered:
            continue

        ordered = tuple(sorted(filtered, key=sort_key))
        compressed_transactions[ordered] += 1

        current = root
        for item in ordered:
            if item not in current.children:
                child = FPNode(item=item, count=0, parent=current)
                current.children[item] = child
                header_table[item].append(child)
            current = current.children[item]
            current.count += 1

    return root, header_table, compressed_transactions


def count_nodes(node: FPNode) -> int:
    total = 1
    for child in node.children.values():
        total += count_nodes(child)
    return total


def generate_candidates(previous_level: set[frozenset[str]], size_k: int) -> set[frozenset[str]]:
    previous_list = sorted(previous_level, key=lambda itemset: tuple(sorted(itemset)))
    previous_lookup = set(previous_level)
    candidates: set[frozenset[str]] = set()

    for index, left in enumerate(previous_list):
        left_sorted = sorted(left)
        for right in previous_list[index + 1 :]:
            right_sorted = sorted(right)
            if left_sorted[: size_k - 2] != right_sorted[: size_k - 2]:
                continue

            candidate = left | right
            if len(candidate) != size_k:
                continue

            if all(
                frozenset(subset) in previous_lookup
                for subset in itertools.combinations(candidate, size_k - 1)
            ):
                candidates.add(candidate)

    return candidates


def count_candidate_supports(
    candidates: set[frozenset[str]],
    compressed_transactions: Counter[tuple[str, ...]],
    size_k: int,
) -> Counter[frozenset[str]]:
    candidate_lookup = set(candidates)
    counts: Counter[frozenset[str]] = Counter()

    for transaction, weight in compressed_transactions.items():
        if len(transaction) < size_k:
            continue
        for subset in itertools.combinations(transaction, size_k):
            candidate = frozenset(subset)
            if candidate in candidate_lookup:
                counts[candidate] += weight

    return counts


def apriori_with_fp_tree(
    transactions: list[list[str]],
    minsup_count: int,
) -> tuple[dict[int, dict[frozenset[str], int]], FPNode, dict[str, list[FPNode]], Counter[tuple[str, ...]]]:
    item_counts = singleton_supports(transactions)
    frequent_singletons = {
        item: count for item, count in item_counts.items() if count >= minsup_count
    }

    fp_root, header_table, compressed_transactions = build_fp_tree(
        transactions,
        frequent_singletons,
    )

    frequent_levels: dict[int, dict[frozenset[str], int]] = {
        1: {frozenset([item]): count for item, count in frequent_singletons.items()}
    }

    previous_level = set(frequent_levels[1].keys())
    size_k = 2

    while previous_level:
        candidates = generate_candidates(previous_level, size_k)
        if not candidates:
            break

        candidate_counts = count_candidate_supports(
            candidates,
            compressed_transactions,
            size_k,
        )
        current_level = {
            itemset: count
            for itemset, count in candidate_counts.items()
            if count >= minsup_count
        }

        if not current_level:
            break

        frequent_levels[size_k] = current_level
        previous_level = set(current_level.keys())
        size_k += 1

    return frequent_levels, fp_root, header_table, compressed_transactions


def sorted_itemsets(
    frequent_levels: dict[int, dict[frozenset[str], int]]
) -> list[tuple[tuple[str, ...], int]]:
    results: list[tuple[tuple[str, ...], int]] = []
    for level in sorted(frequent_levels):
        for itemset, support in frequent_levels[level].items():
            results.append((tuple(sorted(itemset)), support))
    results.sort(key=lambda entry: (-len(entry[0]), -entry[1], entry[0]))
    return results


def generate_association_rules(
    frequent_levels: dict[int, dict[frozenset[str], int]],
    transaction_count: int,
    min_confidence: float,
) -> list[AssociationRule]:
    support_map: dict[frozenset[str], int] = {}
    for level in frequent_levels.values():
        support_map.update(level)

    rules: list[AssociationRule] = []

    for itemset, itemset_support in support_map.items():
        if len(itemset) < 2:
            continue

        ordered_items = sorted(itemset)
        for size in range(1, len(ordered_items)):
            for antecedent_items in itertools.combinations(ordered_items, size):
                antecedent = frozenset(antecedent_items)
                consequent = itemset - antecedent

                antecedent_support = support_map.get(antecedent)
                consequent_support = support_map.get(consequent)
                if not antecedent_support or not consequent_support:
                    continue

                confidence = itemset_support / antecedent_support
                if confidence < min_confidence:
                    continue

                consequent_ratio = consequent_support / transaction_count
                if consequent_ratio == 0:
                    continue

                rules.append(
                    AssociationRule(
                        antecedent=tuple(sorted(antecedent)),
                        consequent=tuple(sorted(consequent)),
                        support_count=itemset_support,
                        support_ratio=itemset_support / transaction_count,
                        confidence=confidence,
                        lift=confidence / consequent_ratio,
                    )
                )

    rules.sort(
        key=lambda rule: (
            -rule.lift,
            -rule.confidence,
            -rule.support_count,
            rule.antecedent,
            rule.consequent,
        )
    )
    return rules


def print_summary(
    transactions: list[list[str]],
    numeric_columns: set[str],
    minsup_count: int,
    minsup_ratio: float,
    median_support_ratio: float,
    std_support_ratio: float,
    fp_root: FPNode,
    header_table: dict[str, list[FPNode]],
    compressed_transactions: Counter[tuple[str, ...]],
    frequent_levels: dict[int, dict[frozenset[str], int]],
    top_n: int,
) -> None:
    results = sorted_itemsets(frequent_levels)
    transaction_count = len(transactions)

    print("=== Configuration ===")
    print(f"Transactions              : {transaction_count}")
    print(f"mediane(supports 1-item)  : {median_support_ratio:.4f} ({median_support_ratio * 100:.2f}%)")
    print(f"ecart_type(supports)      : {std_support_ratio:.4f} ({std_support_ratio * 100:.2f}%)")
    print(f"minsup dynamique (%)      : {minsup_ratio * 100:.2f}%")
    print()

    print("=== FP-tree results ===")
    print(f"Noeuds dans le FP-tree    : {count_nodes(fp_root)}")
    print(f"Items dans header table   : {len(header_table)}")
    print(f"Transactions compressees  : {len(compressed_transactions)}")
    print()

    print("=== Frequent itemsets ===")
    if not results:
        print("Aucun itemset frequent trouve.")
        return

    for itemset, support in results[:top_n]:
        ratio = support / transaction_count
        print(f"{' , '.join(itemset)} -> support={support} ({ratio:.4f})")


def print_rules(rules: list[AssociationRule], top_rules: int) -> None:
    print()
    print("=== Association rules ===")
    if not rules:
        print("Aucune regle d'association ne satisfait le seuil choisi.")
        return

    for rule in rules[:top_rules]:
        print(
            f"{' , '.join(rule.antecedent)} => {' , '.join(rule.consequent)} "
            f"[support={rule.support_count} ({rule.support_ratio:.4f}), "
            f"confidence={rule.confidence:.4f}, lift={rule.lift:.4f}]"
        )


def parse_args() -> argparse.Namespace:
    default_csv = Path(__file__).with_name("student_performance_data.csv")
    parser = argparse.ArgumentParser(
        description=(
            "Apriori avec compression de transactions par FP-tree et minsup "
            "dynamique base sur la mediane et l'ecart-type."
        )
    )
    parser.add_argument(
        "--csv",
        default=str(default_csv),
        help=(
            "Chemin du fichier CSV source. "
            f"Par defaut: {default_csv.name}"
        ),
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=4,
        help="Nombre de classes utilisees pour discretiser les colonnes numeriques.",
    )
    parser.add_argument(
        "--ignore",
        nargs="*",
        default=["student_id"],
        help="Colonnes a ignorer dans la creation des transactions.",
    )
    parser.add_argument(
        "--std-factor",
        type=float,
        default=0.50,
        help="Coefficient applique a l'ecart-type pour le calcul du minsup.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=30,
        help="Nombre maximum d'itemsets frequents a afficher.",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.60,
        help="Seuil minimum de confiance pour generer les regles d'association.",
    )
    parser.add_argument(
        "--top-rules",
        type=int,
        default=20,
        help="Nombre maximum de regles d'association a afficher.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    csv_path = Path(args.csv)
    if not csv_path.is_absolute():
        csv_path = Path(__file__).resolve().parent / csv_path

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Fichier CSV introuvable: {csv_path}. "
            "Utilisez --csv pour fournir le bon chemin."
        )

    ignored_columns = set(args.ignore)

    transactions, numeric_columns = load_transactions_from_csv(
        csv_path=csv_path,
        bins=args.bins,
        ignored_columns=ignored_columns,
    )

    initial_singletons = singleton_supports(transactions)
    minsup_count, minsup_ratio, median_support_ratio, std_support_ratio = dynamic_minsup(
        initial_singletons,
        std_factor=args.std_factor,
        transaction_count=len(transactions),
    )

    frequent_levels, fp_root, header_table, compressed_transactions = apriori_with_fp_tree(
        transactions,
        minsup_count=minsup_count,
    )
    rules = generate_association_rules(
        frequent_levels=frequent_levels,
        transaction_count=len(transactions),
        min_confidence=args.min_confidence,
    )

    print_summary(
        transactions=transactions,
        numeric_columns=numeric_columns,
        minsup_count=minsup_count,
        minsup_ratio=minsup_ratio,
        median_support_ratio=median_support_ratio,
        std_support_ratio=std_support_ratio,
        fp_root=fp_root,
        header_table=header_table,
        compressed_transactions=compressed_transactions,
        frequent_levels=frequent_levels,
        top_n=args.top_n,
    )
    print_rules(rules, top_rules=args.top_rules)


if __name__ == "__main__":
    main()
