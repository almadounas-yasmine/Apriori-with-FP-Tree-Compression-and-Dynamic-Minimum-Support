# Apriori with FP-Tree Compression and Dynamic Minimum Support

An improved implementation of the **Apriori** algorithm for mining frequent itemsets and **association rules** from tabular data. It combines four techniques:

- automatic conversion of tabular data (including numeric columns) into transactions of items;
- a **dynamic `minsup`** computed from the distribution of item supports;
- **compression of transactions** with an FP-tree;
- generation of **association rules** (support, confidence, lift) from the frequent itemsets.

Written in pure Python, using only the standard library.

---

## Table of Contents

1. [Motivation](#1-motivation)
2. [How It Works](#2-how-it-works)
3. [Dynamic Minimum Support](#3-dynamic-minimum-support)
4. [FP-Tree Compression](#4-fp-tree-compression)
5. [Frequent Itemsets and Association Rules](#5-frequent-itemsets-and-association-rules)
6. [Advantages](#6-advantages)
7. [Installation and Usage](#7-installation-and-usage)
8. [Command-Line Options](#8-command-line-options)
9. [Example Output](#9-example-output)
10. [Project Structure](#10-project-structure)
11. [Conclusion](#11-conclusion)

---

## 1. Motivation

Classic Apriori extracts frequent itemsets and then generates association rules, but its efficiency and quality can suffer in several situations:

- **A fixed `minsup`** either discards useful frequent itemsets (information loss) or keeps too many weak ones (useless redundancy). It also depends heavily on the user's intuition.
- **Large datasets** produce a large number of itemsets and candidates, which makes counting expensive.
- **Continuous numeric columns** cannot be used directly as symbolic items.

To address these limits, this project:

1. discretizes numeric columns into intervals so they become usable items;
2. computes `minsup` automatically from the data;
3. compresses the transactions with an FP-tree and groups identical ones with a weight;
4. generates association rules from the frequent itemsets.

## 2. How It Works

### Step 1 – Data preparation

The CSV file is read (the delimiter is detected automatically among `, ; | \t`). Columns can be ignored (by default `student_id`). Each remaining column is handled according to its type:

- **Categorical columns** become items of the form `column=value`.
- **Numeric columns** are detected automatically and discretized into quantile-based intervals (4 by default), giving items such as `column=[12.50,18.00]`. A constant column becomes `column=constant`.
- Empty values are skipped, and duplicate items inside a transaction are removed.

### Step 2 – Single-item supports

`singleton_supports()` counts how many transactions contain each individual item. With `N` the number of transactions, the relative support of an item `i` is:

```
s_i = support(i) / N
```

Working with relative supports (percentages) makes the values easier to interpret than absolute counts.

### Step 3 – Dynamic `minsup`

See [Dynamic Minimum Support](#3-dynamic-minimum-support).

### Step 4 – FP-tree construction and compression

See [FP-Tree Compression](#4-fp-tree-compression).

### Step 5 – Frequent itemset generation (Apriori)

Implemented by `generate_candidates()`, `count_candidate_supports()` and `apriori_with_fp_tree()`:

1. Start from the frequent 1-itemsets.
2. Generate candidate k-itemsets by joining frequent (k−1)-itemsets, and prune any candidate that has an infrequent (k−1)-subset.
3. Count candidate supports on the compressed transactions and keep those with `support ≥ minsup`.
4. Repeat until no new frequent itemset is found.

### Step 6 – Association rules

See [Frequent Itemsets and Association Rules](#5-frequent-itemsets-and-association-rules).

## 3. Dynamic Minimum Support

In classic Apriori, `minsup` is chosen manually (for example 20% or 30%), which may not suit the dataset. Here it is computed by `dynamic_minsup()`:

```
s_i          = support(i) / N
m            = median(s_i)
sigma        = std_dev(s_i)
minsup_ratio = m - alpha * sigma
minsup_count = ceil(minsup_ratio * N)
```

where `alpha` is the standard-deviation factor (`--std-factor`, default `0.5`). The ratio is clamped to a safe range so that `minsup_count` always lies between `1` and `N`.

**Example** (on the student performance dataset): median = 0.2500 (25.00%), standard deviation = 0.1057 (10.57%), giving a dynamic `minsup` of about **19.71%**.

### Why median and standard deviation?

- **The median** represents the central value of the 1-itemset supports. It is more robust than the mean when extreme values exist: some items are very frequent and others much rarer, and the mean would be pulled toward the dominant items.
- **The standard deviation** measures how spread out the supports are around that central value. When it is high, supports are very varied, and keeping `minsup` too close to the median would be too strict and would eliminate many potentially interesting patterns. Subtracting `alpha * sigma` lowers the threshold accordingly.

## 4. FP-Tree Compression

After `minsup` is computed, only the frequent 1-itemsets are kept and `build_fp_tree()` builds the FP-tree:

- infrequent items are removed from each transaction;
- the remaining items are sorted by **decreasing support**;
- they are inserted into a **prefix tree**, so common prefixes are shared;
- a header table links each item to its nodes in the tree.

In addition, the `compressed_transactions` structure groups identical filtered transactions together with a **weight**. Candidate counting then processes each distinct transaction once instead of repeating it, which reduces redundant work, especially when many transactions share the same structure.

## 5. Frequent Itemsets and Association Rules

Once the frequent itemsets are extracted, `generate_association_rules()` produces rules `X => Y` and computes:

```
support(X => Y)    = support(X ∪ Y) / N
confidence(X => Y) = support(X ∪ Y) / support(X)
lift(X => Y)       = confidence(X => Y) / support(Y)
```

Rules below the minimum confidence (`--min-confidence`, default `0.60`) are discarded. The remaining rules are sorted by lift, then confidence, then support.

## 6. Advantages

- **Smaller data before mining**: infrequent items are removed and identical transactions are merged.
- **No manual `minsup`**: the threshold adapts to each dataset.
- **Compression** of the transactions with an FP-tree.
- **Lower counting cost**, thanks to weighted compressed transactions.
- **Numeric columns supported** through automatic discretization.
- Using **median and standard deviation** balances robustness and adaptability.

## 7. Installation and Usage

Requires Python 3.10 or later (no external dependencies).

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

# 2. Place your CSV file next to the script
#    (default name: student_performance_data.csv)

# 3. Run
python apriori_fp_dynamic.py
```

With custom options:

```bash
python apriori_fp_dynamic.py --csv data.csv --bins 5 --ignore id name --std-factor 0.5 --min-confidence 0.7
```

## 8. Command-Line Options

| Option | Default | Description |
|--------|---------|-------------|
| `--csv` | `student_performance_data.csv` | Path to the source CSV file |
| `--bins` | `4` | Number of intervals used to discretize numeric columns |
| `--ignore` | `student_id` | Columns to exclude from the transactions |
| `--std-factor` | `0.50` | Coefficient `alpha` applied to the standard deviation in the `minsup` formula |
| `--top-n` | `30` | Maximum number of frequent itemsets to display |
| `--min-confidence` | `0.60` | Minimum confidence required to keep an association rule |
| `--top-rules` | `20` | Maximum number of association rules to display |

## 9. Example Output

The program prints four sections:

```
=== Configuration ===
Transactions              : ...
mediane(supports 1-item)  : 0.2500 (25.00%)
ecart_type(supports)      : 0.1057 (10.57%)
minsup dynamique (%)      : 19.71%

=== FP-tree results ===
Noeuds dans le FP-tree    : ...
Items dans header table   : ...
Transactions compressees  : ...

=== Frequent itemsets ===
itemA , itemB -> support=... (0.xxxx)

=== Association rules ===
itemA => itemB [support=... (0.xxxx), confidence=0.xxxx, lift=x.xxxx]
```

<!-- Optional: add real results from your dataset here -->

## 10. Project Structure

```
.
├── apriori_fp_dynamic.py          # Full implementation
├── student_performance_data.csv   # Input dataset (place it here)
└── README.md
```

Main functions:

| Function | Role |
|----------|------|
| `load_transactions_from_csv()` | Reads the CSV, discretizes numeric columns, builds transactions |
| `singleton_supports()` | Counts the support of each single item |
| `dynamic_minsup()` | Computes `minsup` from the median and standard deviation |
| `build_fp_tree()` | Builds the FP-tree and the compressed transactions |
| `generate_candidates()` | Generates and prunes candidate itemsets |
| `count_candidate_supports()` | Counts candidate supports on compressed transactions |
| `apriori_with_fp_tree()` | Runs the level-wise frequent itemset search |
| `generate_association_rules()` | Produces rules with support, confidence and lift |

## 11. Conclusion

This hybrid algorithm is an efficient and coherent way to extract frequent itemsets. It combines preprocessing, dynamic `minsup` computation, FP-tree compression, frequent itemset generation and association rules. Compared with plain Apriori, it offers more flexibility, a better fit to the data, and a potential reduction in counting cost.
