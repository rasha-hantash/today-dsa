"""Audit problem difficulty labels in curriculum.md against LeetCode.

Source of truth: LeetCode's public `/api/problems/all/` (3.9k problems with
title + difficulty). For each curriculum problem with a difficulty tag,
look up the canonical difficulty by title (with light normalization) and
report mismatches.

Output: difficulty-audit.md in the repo root.
"""

from __future__ import annotations

import json
import re
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from recall_engine import parse_curriculum  # noqa: E402

LC_API = "https://leetcode.com/api/problems/all/"
LC_LEVEL = {1: "E", 2: "M", 3: "H"}

# Abbreviation expansions for curriculum names → LeetCode titles.
_NAME_OVERRIDES: dict[str, str] = {
    # The curriculum uses short/familiar names; LeetCode uses the full form.
    "Lowest Common Ancestor of a BST": "Lowest Common Ancestor of a Binary Search Tree",
    "Validate BST": "Validate Binary Search Tree",
    "Kth Smallest Element in a BST": "Kth Smallest Element in a BST",
    "Construct Tree from Preorder and Inorder": "Construct Binary Tree from Preorder and Inorder Traversal",
    "Binary Tree Right Side View": "Binary Tree Right Side View",
    "Best Time to Buy and Sell Stock": "Best Time to Buy and Sell Stock",
    "Best Time to Buy and Sell Stock With Cooldown": "Best Time to Buy and Sell Stock with Cooldown",
    "Min Cost Climbing Stairs": "Min Cost Climbing Stairs",
    "Remove Nth Node From End": "Remove Nth Node From End of List",
    "Find the Duplicate Number": "Find the Duplicate Number",
    "Reverse Nodes in K-Group": "Reverse Nodes in k-Group",
    "Merge K Sorted Lists": "Merge k Sorted Lists",
    "Top K Frequent Elements": "Top K Frequent Elements",
    "Find Median From Data Stream": "Find Median from Data Stream",
    "K Closest Points to Origin": "K Closest Points to Origin",
    "Kth Largest Element in an Array": "Kth Largest Element in an Array",
    "Kth Largest Element in a Stream": "Kth Largest Element in a Stream",
    "Last Stone Weight": "Last Stone Weight",
    "Task Scheduler": "Task Scheduler",
    "Design Twitter": "Design Twitter",
    "Container With Most Water": "Container With Most Water",
    "Trapping Rain Water": "Trapping Rain Water",
    "Permutation in String": "Permutation in String",
    "Minimum Window Substring": "Minimum Window Substring",
    "Sliding Window Maximum": "Sliding Window Maximum",
    "Longest Substring Without Repeating Characters": "Longest Substring Without Repeating Characters",
    "Longest Repeating Character Replacement": "Longest Repeating Character Replacement",
    "Daily Temperatures": "Daily Temperatures",
    "Car Fleet": "Car Fleet",
    "Largest Rectangle in Histogram": "Largest Rectangle in Histogram",
    "Search a 2D Matrix": "Search a 2D Matrix",
    "Koko Eating Bananas": "Koko Eating Bananas",
    "Find Minimum in Rotated Sorted Array": "Find Minimum in Rotated Sorted Array",
    "Search in Rotated Sorted Array": "Search in Rotated Sorted Array",
    "Time Based Key-Value Store": "Time Based Key-Value Store",
    "Median of Two Sorted Arrays": "Median of Two Sorted Arrays",
    "Number of Islands": "Number of Islands",
    "Max Area of Island": "Max Area of Island",
    "Clone Graph": "Clone Graph",
    "Walls and Gates": "Walls and Gates",
    "Rotting Oranges": "Rotting Oranges",
    "Pacific Atlantic Water Flow": "Pacific Atlantic Water Flow",
    "Surrounded Regions": "Surrounded Regions",
    "Course Schedule": "Course Schedule",
    "Course Schedule II": "Course Schedule II",
    "Redundant Connection": "Redundant Connection",
    "Number of Connected Components in an Undirected Graph": "Number of Connected Components in an Undirected Graph",
    "Graph Valid Tree": "Graph Valid Tree",
    "Word Ladder": "Word Ladder",
    "Reconstruct Itinerary": "Reconstruct Itinerary",
    "Min Cost to Connect All Points": "Min Cost to Connect All Points",
    "Network Delay Time": "Network Delay Time",
    "Swim in Rising Water": "Swim in Rising Water",
    "Alien Dictionary": "Alien Dictionary",
    "Cheapest Flights Within K Stops": "Cheapest Flights Within K Stops",
    "Word Search": "Word Search",
    "Word Search II": "Word Search II",
    "Letter Combinations of a Phone Number": "Letter Combinations of a Phone Number",
    "N-Queens": "N-Queens",
    "Climbing Stairs": "Climbing Stairs",
    "House Robber": "House Robber",
    "House Robber II": "House Robber II",
    "Longest Palindromic Substring": "Longest Palindromic Substring",
    "Palindromic Substrings": "Palindromic Substrings",
    "Decode Ways": "Decode Ways",
    "Coin Change": "Coin Change",
    "Maximum Product Subarray": "Maximum Product Subarray",
    "Word Break": "Word Break",
    "Longest Increasing Subsequence": "Longest Increasing Subsequence",
    "Partition Equal Subset Sum": "Partition Equal Subset Sum",
    "Unique Paths": "Unique Paths",
    "Longest Common Subsequence": "Longest Common Subsequence",
    "Edit Distance": "Edit Distance",
    "Distinct Subsequences": "Distinct Subsequences",
    "Burst Balloons": "Burst Balloons",
    "Regular Expression Matching": "Regular Expression Matching",
    "Interleaving String": "Interleaving String",
    "Target Sum": "Target Sum",
    "Maximum Subarray": "Maximum Subarray",
    "Jump Game": "Jump Game",
    "Jump Game II": "Jump Game II",
    "Gas Station": "Gas Station",
    "Hand of Straights": "Hand of Straights",
    # Curriculum paraphrases / shortened LeetCode titles.
    "Find All Possible Recipes": "Find All Possible Recipes from Given Supplies",
    "Maximum XOR": "Maximum XOR of Two Numbers in an Array",
    "Skyline": "The Skyline Problem",
    "Partition Labels": "Partition Labels",
    "Valid Parenthesis String": "Valid Parenthesis String",
    "Insert Interval": "Insert Interval",
    "Merge Intervals": "Merge Intervals",
    "Non-overlapping Intervals": "Non-overlapping Intervals",
    "Meeting Rooms": "Meeting Rooms",
    "Meeting Rooms II": "Meeting Rooms II",
    "Minimum Interval to Include Each Query": "Minimum Interval to Include Each Query",
    "Rotate Image": "Rotate Image",
    "Spiral Matrix": "Spiral Matrix",
    "Set Matrix Zeroes": "Set Matrix Zeroes",
    "Happy Number": "Happy Number",
    "Plus One": "Plus One",
    "Pow(x, n)": "Pow(x, n)",
    "Multiply Strings": "Multiply Strings",
    "Detect Squares": "Detect Squares",
    "Single Number": "Single Number",
    "Number of 1 Bits": "Number of 1 Bits",
    "Counting Bits": "Counting Bits",
    "Reverse Bits": "Reverse Bits",
    "Missing Number": "Missing Number",
    "Sum of Two Integers": "Sum of Two Integers",
    "Reverse Integer": "Reverse Integer",
    "Subsets": "Subsets",
    "Subsets II": "Subsets II",
    "Combination Sum": "Combination Sum",
    "Combination Sum II": "Combination Sum II",
    "Permutations": "Permutations",
    "Palindrome Partitioning": "Palindrome Partitioning",
    "Two Sum": "Two Sum",
    "Two Sum II Input Array Is Sorted": "Two Sum II - Input Array Is Sorted",
    "Two Sum II": "Two Sum II - Input Array Is Sorted",
    "3Sum": "3Sum",
    "4Sum": "4Sum",
    "Valid Palindrome": "Valid Palindrome",
    "Valid Palindrome II": "Valid Palindrome II",
    "Reverse String": "Reverse String",
    "Valid Anagram": "Valid Anagram",
    "Group Anagrams": "Group Anagrams",
    "Contains Duplicate": "Contains Duplicate",
    "Contains Duplicate II": "Contains Duplicate II",
    "Find Pivot Index": "Find Pivot Index",
    "Find All Numbers Disappeared in an Array": "Find All Numbers Disappeared in an Array",
    "Range Sum Query - Immutable": "Range Sum Query - Immutable",
    "Encode and Decode Strings": "Encode and Decode Strings",
    "Encode and Decode TinyURL": "Encode and Decode TinyURL",
    "Product of Array Except Self": "Product of Array Except Self",
    "Valid Sudoku": "Valid Sudoku",
    "Sudoku Solver": "Sudoku Solver",
    "Longest Consecutive Sequence": "Longest Consecutive Sequence",
    "Binary Search": "Binary Search",
    "Reverse Linked List": "Reverse Linked List",
    "Merge Two Sorted Lists": "Merge Two Sorted Lists",
    "Linked List Cycle": "Linked List Cycle",
    "Reorder List": "Reorder List",
    "Copy List with Random Pointer": "Copy List with Random Pointer",
    "Add Two Numbers": "Add Two Numbers",
    "LRU Cache": "LRU Cache",
    "LFU Cache": "LFU Cache",
    "Invert Binary Tree": "Invert Binary Tree",
    "Maximum Depth of Binary Tree": "Maximum Depth of Binary Tree",
    "Diameter of Binary Tree": "Diameter of Binary Tree",
    "Same Tree": "Same Tree",
    "Subtree of Another Tree": "Subtree of Another Tree",
    "Balanced Binary Tree": "Balanced Binary Tree",
    "Binary Tree Level Order Traversal": "Binary Tree Level Order Traversal",
    "Count Good Nodes in Binary Tree": "Count Good Nodes in Binary Tree",
    "Binary Tree Maximum Path Sum": "Binary Tree Maximum Path Sum",
    "Serialize and Deserialize Binary Tree": "Serialize and Deserialize Binary Tree",
    "Implement Trie (Prefix Tree)": "Implement Trie (Prefix Tree)",
    "Design Add and Search Word Data Structure": "Design Add and Search Words Data Structure",
    "Design Add And Search Words Data Structure": "Design Add and Search Words Data Structure",
    "Valid Parentheses": "Valid Parentheses",
    "Min Stack": "Min Stack",
    "Evaluate Reverse Polish Notation": "Evaluate Reverse Polish Notation",
    "Generate Parentheses": "Generate Parentheses",
    "Online Stock Span": "Online Stock Span",
    "Maximum Frequency Stack": "Maximum Frequency Stack",
    "Asteroid Collision": "Asteroid Collision",
    "Validate Stack Sequences": "Validate Stack Sequences",
    "Decode String": "Decode String",
    "Removing Stars From a String": "Removing Stars From a String",
    "Find the Closest Palindrome": "Find the Closest Palindrome",
    "Count Binary Substrings": "Count Binary Substrings",
    "Implement Stack using Queues": "Implement Stack using Queues",
    "Number of Recent Calls": "Number of Recent Calls",
    "Find K Closest Elements": "Find K Closest Elements",
    "Sort Colors": "Sort Colors",
    "Two Sum Less Than K": "Two Sum Less Than K",
    "K-diff Pairs in an Array": "K-diff Pairs in an Array",
    "Squares of a Sorted Array": "Squares of a Sorted Array",
    "Move Zeroes": "Move Zeroes",
    "Backspace String Compare": "Backspace String Compare",
    "Sort Characters By Frequency": "Sort Characters By Frequency",
    "Find Words That Can Be Formed by Characters": "Find Words That Can Be Formed by Characters",
    "Roman to Integer": "Roman to Integer",
    "Integer to Roman": "Integer to Roman",
    "Find First and Last Position of Element in Sorted Array": "Find First and Last Position of Element in Sorted Array",
    "Successful Pairs of Spells and Potions": "Successful Pairs of Spells and Potions",
    "Ugly Number": "Ugly Number",
    "First Bad Version": "First Bad Version",
    "Guess Number Higher or Lower": "Guess Number Higher or Lower",
    "Squareroot of a Number": "Sqrt(x)",
    "Sqrt(x)": "Sqrt(x)",
    "Capacity to Ship Packages Within D Days": "Capacity To Ship Packages Within D Days",
    "Split Array Largest Sum": "Split Array Largest Sum",
    "Single Number II": "Single Number II",
    "Bitwise AND of Numbers Range": "Bitwise AND of Numbers Range",
    "Power of Two": "Power of Two",
    "Add Binary": "Add Binary",
    "Pascals Triangle": "Pascal's Triangle",
    "Pascal's Triangle": "Pascal's Triangle",
}


def _normalize(title: str) -> str:
    """Lowercase, strip punctuation/whitespace for matching."""
    s = title.lower()
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s


def load_leetcode_index() -> dict[str, str]:
    """{normalized_title: 'E'|'M'|'H'} for every LeetCode problem."""
    req = urllib.request.Request(
        LC_API,
        headers={"User-Agent": "Mozilla/5.0 (audit-script)"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.load(resp)
    out: dict[str, str] = {}
    for pair in data["stat_status_pairs"]:
        title = pair["stat"]["question__title"]
        level = pair["difficulty"]["level"]
        out[_normalize(title)] = LC_LEVEL[level]
    return out


def lookup_difficulty(name: str, index: dict[str, str]) -> str | None:
    """Resolve curriculum problem name → LeetCode difficulty."""
    candidate = _NAME_OVERRIDES.get(name, name)
    return index.get(_normalize(candidate))


def main() -> int:
    curriculum_md = (REPO_ROOT / "curriculum.template.md").read_text()
    problems = parse_curriculum(curriculum_md)
    index = load_leetcode_index()

    # Re-walk curriculum.md to capture line numbers (parse_curriculum drops them).
    line_for_name: dict[str, int] = {}
    for i, raw in enumerate(curriculum_md.splitlines(), start=1):
        for p in problems:
            short = p.text.split("] -> ", 1)[-1]
            if short in raw and short not in line_for_name:
                line_for_name[short] = i

    mismatches: list[tuple[str, str, str, int | None]] = []
    unresolved: list[tuple[str, str, int | None]] = []
    ok = 0

    for p in problems:
        if not p.difficulty:
            continue
        # Company-question entries point to local stub files (link suppressed
        # in parse_curriculum) — they have no LeetCode equivalent, skip them.
        if p.link is None:
            continue
        name = p.text.split("] -> ", 1)[-1]
        actual = lookup_difficulty(name, index)
        line = line_for_name.get(name)
        if actual is None:
            unresolved.append((name, p.difficulty, line))
            continue
        if actual != p.difficulty:
            mismatches.append((name, p.difficulty, actual, line))
        else:
            ok += 1

    full = {"E": "Easy", "M": "Medium", "H": "Hard"}
    out: list[str] = []
    out.append("# Difficulty Audit — curriculum.md vs LeetCode")
    out.append("")
    out.append(
        f"Checked {ok + len(mismatches) + len(unresolved)} labelled problems · "
        f"**{ok} correct** · **{len(mismatches)} mismatched** · "
        f"**{len(unresolved)} unresolved**."
    )
    out.append("")
    out.append("Source of truth: LeetCode `/api/problems/all/` (matched by title).")
    out.append("")
    out.append("## Mismatches")
    out.append("")
    if not mismatches:
        out.append("_None._")
    else:
        out.append("| Line | Problem | Claimed | Actual |")
        out.append("|---:|---|:-:|:-:|")
        for name, claimed, actual, line in mismatches:
            out.append(
                f"| {line or '?'} | {name} | "
                f"{full[claimed]} | **{full[actual]}** |"
            )
    out.append("")
    out.append("## Unresolved (no LeetCode title match)")
    out.append("")
    if not unresolved:
        out.append("_None._")
    else:
        out.append("These need a manual name override in `scripts/audit_difficulty.py`")
        out.append("(or are LC-only / variants under a different LeetCode title).")
        out.append("")
        out.append("| Line | Problem | Claimed |")
        out.append("|---:|---|:-:|")
        for name, claimed, line in unresolved:
            out.append(f"| {line or '?'} | {name} | {full[claimed]} |")

    out.append("")
    (REPO_ROOT / "difficulty-audit.md").write_text("\n".join(out) + "\n")
    print(
        f"Wrote difficulty-audit.md · "
        f"{ok} ok · {len(mismatches)} mismatch · {len(unresolved)} unresolved"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
