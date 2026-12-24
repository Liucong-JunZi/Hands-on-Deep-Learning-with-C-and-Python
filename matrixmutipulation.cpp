#include <cstddef>

template <typename T, std::size_t N,std::size_t M,std::size_t K>
struct Matrix3D {
    T data[N][M][K];
    constexpr std::size_t size() const noexcept { return N * M * K; }
    constexpr std::size_t rows() const noexcept { return N ; }//编译期求值使得 直接返回自定义矩阵的大小
    constexpr std::size_t cols() const noexcept { return M ; }//编译期求值使得 直接返回自定义矩阵的大小
    constexpr std::size_t depth() const noexcept { return K ; }//编译期求值使得 直接返回自定义矩阵的大小
};

template <typename T, std::size_t N,std::size_t M>
struct Matrix2D {
    T data[N][M];
    constexpr std::size_t size() const noexcept { return N * M; }
    constexpr std::size_t rows() const noexcept { return N ; }//编译期求值使得 直接返回自定义矩阵的大小
    constexpr std::size_t cols() const noexcept { return M ; }
    
};

template <typename T, std::size_t N, std::size_t M, std::size_t P>
constexpr Matrix2D<T, N, P> multiply_matrices(const Matrix2D<T, N, M>& a, const Matrix2D<T, M, P>& b) {
    Matrix2D<T, N, P> result{};
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = 0; j < P; ++j) {
            for (std::size_t k = 0; k < M; ++k) {
                result.data[i][j] += a.data[i][k] * b.data[k][j];
            }
        }
    }
    return result;
}//求解矩阵乘法

template <typename T, std::size_t N, std::size_t M, std::size_t P>
constexpr Matrix2D<T, N, P> add_matrices(const Matrix2D<T, N, M>& a, const Matrix2D<T, M, P>& b) {
    Matrix2D<T, N, P> result{};
    for(std::size_t i = 0 ; i < N ; ++i){
        for(std::size_t j = 0 ; j < M ;++j){
            result.data[i][j]=a.data[i][j] + b.data[i][j];
        }
    }
};//求解矩阵加法

template <typename T, std::size_t N, std::size_t M>
constexpr Matrix2D<T,N,M> negation_matrices(const Matrix2D<T, N, M>& a){
    Matrix2D<T, N, M> result{};
    for(std::size_t i = 0 ; i < N ; ++i){
        for(std::size_t j = 0 ; j < M ;++j){
            result.data[i][j]= -a.data[i][j] ;
        }
    }
};//矩阵求反

template <typename T, std::size_t N, std::size_t M>
constexpr Matrix2D<T,N,M> inverse_matrices(const Matrix2D<T, N, M>& a){
    
};//矩阵求逆,卡住了,先应该写一个 线性方程组求解和 选择部分矩阵输出,还有线性方程组拼接的函数

template <typename T, std::size_t N, std::size_t M>
constexpr bool full_rank_matrices(const Matrix2D<T, N, M>& a){
    
};