from pathlib import Path
import csv, math
root = Path(__file__).resolve().parents[1] / 'results'
with open(root/'confusion_matrix.csv', encoding='utf-8') as f:
    rows = list(csv.reader(f))
matrix = [[int(v) for v in row[1:]] for row in rows[1:]]
n=sum(map(sum,matrix))
f1=[2*matrix[i][i]/(sum(matrix[i])+sum(row[i] for row in matrix)) for i in range(3)]
accuracy=sum(matrix[i][i] for i in range(3))/n
with open(root/'test_results.csv', encoding='utf-8') as f:
    winner=next(r for r in csv.DictReader(f) if r['selected_on_validation']=='True')
assert n==9664
assert math.isclose(sum(f1)/3,float(winner['test_macro_f1']),abs_tol=1e-12)
assert math.isclose(accuracy,float(winner['accuracy']),abs_tol=1e-12)
print(f'Macro-F1: {sum(f1)/3:.6f}; accuracy: {accuracy:.6f}; N={n}')
