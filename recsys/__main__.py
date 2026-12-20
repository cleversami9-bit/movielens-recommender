"""CLI: python -m recsys build | evaluate | recommend"""
from __future__ import annotations

import argparse
import json
import sys

from .build import main as build_main
from .data import leave_last_out, load_movies, load_ratings
from .evaluate import evaluate_all
from .models import ItemItemCF, PopularityRecommender, SVDRecommender


def cmd_evaluate(args) -> int:
    ratings, movies = load_ratings(), load_movies()
    train, test = leave_last_out(ratings)
    report = evaluate_all([PopularityRecommender(), ItemItemCF(), SVDRecommender()],
                          train, test, k=args.k, catalogue=len(movies))
    print(json.dumps(report, indent=2))
    return 0


def cmd_recommend(args) -> int:
    from .build import recommend_for
    ratings, movies = load_ratings(), load_movies()
    model = SVDRecommender(components=32).fit(ratings)
    if args.user not in set(ratings["userId"]):
        print(f"error: no such user {args.user}")
        return 2
    rows = recommend_for(model, ratings, args.user, movies, args.k)
    for row in rows:
        print(f"{row['movieId']:>6}  {row['title']}  [{row['genres']}]")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="MovieLens recommender.")
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="train, evaluate, export demo + report")
    b.add_argument("--k", type=int, default=10)
    b.add_argument("--demo-users", type=int, default=40)

    e = sub.add_parser("evaluate", help="run the leave-last-out evaluation")
    e.add_argument("--k", type=int, default=10)

    r = sub.add_parser("recommend", help="top-k for one user")
    r.add_argument("--user", type=int, required=True)
    r.add_argument("--k", type=int, default=10)

    args = p.parse_args(argv)
    if args.command == "build":
        return build_main(["--k", str(args.k), "--demo-users", str(args.demo_users)])
    if args.command == "evaluate":
        return cmd_evaluate(args)
    return cmd_recommend(args)


if __name__ == "__main__":
    sys.exit(main())
