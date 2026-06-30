# IA para Tomada de Decisão de Crédito com KNN
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

dados=pd.read_csv("credito.csv")
print("Primeiras linhas:")
print(dados.head())

X=dados.drop("Aprovado",axis=1)
y=dados["Aprovado"]

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)

modelo=KNeighborsClassifier(n_neighbors=3)
modelo.fit(X_train,y_train)

previsoes=modelo.predict(X_test)
acc=accuracy_score(y_test,previsoes)
print(f"Acurácia: {acc*100:.2f}%")

cm=confusion_matrix(y_test,previsoes)
disp=ConfusionMatrixDisplay(cm)
disp.plot()
plt.title("Matriz de Confusão - Crédito")
plt.show()

print("\n=== Teste de novo cliente ===")
idade=float(input("Idade: "))
renda=float(input("Renda: "))
score=float(input("Score: "))
tempo=float(input("Tempo de emprego (anos): "))
valor=float(input("Valor solicitado: "))

novo=scaler.transform([[idade,renda,score,tempo,valor]])
res=modelo.predict(novo)[0]
print("\nResultado:")
print("Crédito APROVADO." if res==1 else "Crédito NEGADO.")
