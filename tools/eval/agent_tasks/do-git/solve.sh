git log --reverse --format=%H | while read -r c; do
  if [ "$(git show "$c:price.py" | python3 - 3 8.29)" != 24.87 ]; then echo "$c" > bad_commit.txt; break; fi
done
