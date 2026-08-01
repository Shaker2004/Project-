# Dataset Summary
Total flows: 3000
## Class balance (full dataset)
| Label    |   count |
|:---------|--------:|
| bulk_tcp |     300 |
| bulk_udp |     300 |
| dns      |     300 |
| ftp      |     300 |
| http     |     300 |
| https    |     300 |
| replay   |     300 |
| ssh      |     300 |
| video    |     300 |
| voip     |     300 |

## Split sizes
train=3000  val=0  test=0

Splits are grouped by capture run (see stratified_split's docstring) -- no run's flows are split across train/val/test. A class with 0 rows in val and/or test below has fewer than 3 distinct captured runs and needs more runs captured before it can get held-out coverage.

## Split class balance (train)
| Label    |   count |
|:---------|--------:|
| bulk_tcp |     300 |
| bulk_udp |     300 |
| dns      |     300 |
| ftp      |     300 |
| http     |     300 |
| https    |     300 |
| replay   |     300 |
| ssh      |     300 |
| video    |     300 |
| voip     |     300 |

## Split class balance (val)
| Label   |
|---------|

## Split class balance (test)
| Label   |
|---------|
