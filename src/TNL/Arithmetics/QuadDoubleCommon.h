//
// Created by stloufra on 5/9/25.
//

#ifndef QUADDOUBLECOMMON_H
#define QUADDOUBLECOMMON_H


#define DOUBLE_SPLITTER 134217729.0                // = 2^27 + 1
#define DOUBLE_SPLIT_THRESH 6.69692879491417e+299  // = 2^996 (1023-27)
#define FLOAT_SPLITTER 4097.0                      // = 2^12 + 1
#define FLOAT_SPLIT_THRESH 4.15383748682786e+34    // = 2^115 (127-12)

#pragma once
//constxepr234
//tnl cxx

//solid object-oriented

/*namespace std {

  template <typename T>
  class numeric_limits<TNL::Arithmetics::Double<T>> : public numeric_limits<double> {
  public:
    static const int digits = 104;
    static const int digits10 = 31;

    inline static constexpr double Splitter() {
       if constexpr (std::is_same<T, double>::value)
       {
          return 134217729.0;
       }
       else if constexpr (std::is_same<T, float>::value)
       {
          return 4097.0;
       }
     }

    inline static constexpr double Threshold() {
       if constexpr (std::is_same<T, double>::value)
       {
          return 6.69692879491417e+299;
       }
       else if constexpr (std::is_same<T, float>::value)
       {
          return 4.15383748682786e+34;
       }
     }
  };
}*/




#include <TNL/Backend/Macros.h>

namespace TNL::Arithmetics {

template< typename T >
struct rne
{
   T sum;
   T error;
};

//ulp chyba pri souctu zpet
//template< typename T = double, typename U = double >
template< typename T, typename U = T, std::enable_if_t< std::is_floating_point_v< T >, int > = 0 >
__cuda_callable__
constexpr rne< U >
split(T value );

/*template< typename T >
__cuda_callable__
void
zeroDouble( T* d );*/

//---------------------------------------------------

template< typename T, std::enable_if_t< std::is_floating_point_v< T > , int > = 0 >
__cuda_callable__
constexpr rne< T >
quick_two_sum(const T a,const T b );

template< typename T, std::enable_if_t< std::is_floating_point_v< T > , int > = 0 >
__cuda_callable__
constexpr rne< T >
quick_two_diff(const T a, const T b );

template< typename T, std::enable_if_t< std::is_floating_point_v< T > , int > = 0 >
__cuda_callable__
constexpr rne< T >
two_sum(const T a, const T b );

template< typename T, std::enable_if_t< std::is_floating_point_v< T > , int > = 0 >
__cuda_callable__
constexpr rne< T >
two_diff(const T a,const T b );

template< typename T, std::enable_if_t< std::is_floating_point_v< T > , int > = 0 >
__cuda_callable__
constexpr rne< T >
two_prod(const T a, const T b );

template< typename T, std::enable_if_t< std::is_floating_point_v< T > , int > = 0 >
__cuda_callable__
constexpr rne< T >
two_sqr(const T a );

template< typename T, std::enable_if_t< std::is_floating_point_v< T > , int > = 0 >
__cuda_callable__
constexpr inline T
nint(const T d );

template< typename T, std::enable_if_t< std::is_floating_point_v< T > , int > = 0 >
__cuda_callable__
constexpr inline T
aint(const T d );



}
#include <TNL/Arithmetics/QuadDoubleCommon.hpp>

#endif //QUADDOUBLECOMMON_H
