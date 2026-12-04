comp:
	g++ -std=c++17 -O2 main.cpp -o main $(shell pkg-config --cflags --libs opencv4)

run:
	./main --lote
