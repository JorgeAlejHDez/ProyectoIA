from datos import cargar_y_explorar_datos
from modelos import entrenar_y_evaluar

def main():
    print("========================================")
    print("  PROYECTO: PREDICCIÓN DE COMPRA (IA)  ")
    print("========================================")
    df = cargar_y_explorar_datos()
    entrenar_y_evaluar(df)
    print("\n========================================")
    print("  PROYECTO FINALIZADO CON ÉXITO         ")
    print("========================================")

if __name__ == "__main__":
    main()