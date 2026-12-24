CXXFLAGS = -std=c++20 -Wall -Wextra -Werror

test: test_tokens
	./test_tokens

test_tokens: test_tokens.cpp tokens.cpp tokens.hpp
	clang++ $(CXXFLAGS) test_tokens.cpp tokens.cpp -o test_tokens

clean:
	rm -f test_tokens
