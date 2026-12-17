#include <stdio.h>

#define MAX(a, b) ((a) > (b) ? (a) : (b))

typedef unsigned long usize;

enum Color { RED, GREEN = 2, BLUE };

struct Point {
    int x;
    int y;
};

typedef struct Point Point;

static int add(int a, int b) {
    return a + b;
}

int fib(int n) {
    if (n <= 1) {
        return n;
    }
    return fib(n - 1) + fib(n - 2);
}

int max_of(int a, int b) {
    if (a > b) {
        return a;
    } else {
        return b;
    }
}

int sum_to(int n) {
    int total = 0;
    for (int i = 1; i <= n; i++) {
        total += i;
    }
    while (total > 1000) {
        total -= 7;
    }
    do {
        total--;
    } while (total > 900);
    return total;
}

int count_vowels(const char *s) {
    int count = 0;
    for (int i = 0; s[i] != '\0'; i++) {
        switch (s[i]) {
        case 'a':
        case 'e':
        case 'i':
        case 'o':
        case 'u':
            count++;
            break;
        default:
            break;
        }
    }
    return count;
}

int factorial(int n) {
    if (n == 0) {
        return 1;
    }
    return n * factorial(n - 1);
}

double dot_product(const double *xs, const double *ys, usize n) {
    double sum = 0.0;
    for (usize i = 0; i < n; i++) {
        sum += xs[i] * ys[i];
    }
    return sum;
}

int classify(int n) {
    int result = 0;
    switch (n) {
    case 0:
        result = 10;
        break;
    case 1:
    case 2:
        result = 20;
        break;
    default:
        result = 30;
        break;
    }
    return result;
}

int goto_demo(int n) {
    int x = 0;
    if (n < 0) {
        goto negative;
    }
    x = n * 2;
    goto done;
negative:
    x = -n;
done:
    return x;
}

int pointer_demo(void) {
    int value = 5;
    int *ptr = &value;
    *ptr += 1;
    int arr[4] = {1, 2, 3, 4};
    Point p = {.x = 1, .y = 2};
    Point *pp = &p;
    pp->x = arr[0];
    int cast_value = (int)3.5;
    int size = (int)sizeof(value);
    Point other = (Point){3, 4};
    _Bool flag = 1;
    if (flag) {
        return *ptr + pp->x + cast_value + size + other.x;
    }
    return flag;
}

int main(void) {
    int total = 0;
    total = add(total, fib(5));
    total += max_of(total, 3);
    total += sum_to(10);
    total += count_vowels("hello");
    total += factorial(4);
    total += classify(total);
    total += goto_demo(total);
    total += pointer_demo();
    total += MAX(total, 1);
    double xs[3] = {1.0, 2.0, 3.0};
    double ys[3] = {4.0, 5.0, 6.0};
    double product = dot_product(xs, ys, 3);
    printf("%d %f\n", total, product);
    return 0;
}
