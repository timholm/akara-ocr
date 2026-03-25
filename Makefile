.PHONY: build test clean

build:
	go build -o bin/akara-ocr ./...

test:
	go test ./...

clean:
	rm -rf bin/
