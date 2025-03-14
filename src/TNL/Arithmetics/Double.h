// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

/***
 * Authors:
 * Oberhuber Tomas, tomas.oberhuber@fjfi.cvut.cz
 * Stloukal Frantisek, fstlouka@cern.ch
 */

#ifndef TNL_Arithmetics_DOUBLE_H
#define TNL_Arithmetics_DOUBLE_H

#pragma once


#define DOUBLE_SPLITTER 134217729.0                  // = 2^27 + 1
#define DOUBLE_SPLIT_THRESH 6.69692879491417e+299    // = 2^996 (1023-27)
#define FLOAT_SPLITTER 4097.0                        // = 2^12 + 1
#define FLOAT_SPLIT_THRESH  4.15383748682786e+34     // = 2^115 (127-12)


#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include "cuda_runtime.h"
#include <TNL/Backend/Macros.h>

#ifdef isnan
#undef isnan
#endif

#ifdef isfinite
#undef isfinite
#endif

#ifdef isinf
#undef isinf
#endif

#ifdef max
#undef max
#endif

#ifdef min
#undef min
#endif

//TODO: FMS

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

namespace TNL::Arithmetics {

template< typename T = double >
class alignas(2 * sizeof(T)) Double
{
public:

   private:
   T data[ 2 ];

	public:
   //----------ASSIGN AND COPY----------------

   __cuda_callable__  Double();

   __cuda_callable__ Double(T hi, T lo);
   __cuda_callable__ Double( int );
   __cuda_callable__ Double( float rhs);
   __cuda_callable__ Double( double rhs);
	__cuda_callable__ Double( const Double< T >&);

   __cuda_callable__ T& operator[]( int idx );
   __cuda_callable__ const T& operator[]( int idx ) const;

   //--------------SELF ADDS AND SUBS-------------
   template< typename U >
   inline  __cuda_callable__ Double < T > &operator+=(const U& a);
	inline __cuda_callable__ Double < T > &operator+=(const Double < T > &a);

	template< typename U >
   inline __cuda_callable__ Double < T > &operator-=(const U& a);
	inline __cuda_callable__ Double < T > &operator-=(const Double < T > &a);

   //UNARY MINUS
   inline __cuda_callable__ Double< T > operator-() const;

   //--------------SELF MULT AND DIVS-------------
   template< typename U >
   inline __cuda_callable__ Double < T > &operator*=(const U& a);
   inline __cuda_callable__ Double < T > &operator*=(const Double < T > &a);

   template< typename U >
   inline __cuda_callable__ Double < T > &operator/=(const U& a);
   inline __cuda_callable__ Double < T > &operator/=(const Double < T > &a);

   //--------------HELP FUNCTIONS-------------

   /* double-double + double-double */
   __cuda_callable__
   static inline Double < T > add(T a, T b);

   __cuda_callable__
   static inline Double < T > ieee_add(const Double< T > &a, const Double< T > &b);

   __cuda_callable__
   static inline Double< T > sloppy_add(const Double< T > &a, const Double< T > &b);

   __cuda_callable__
   static inline Double<T> sloppy_div(const Double<T> &a, const Double<T> &b);

   __cuda_callable__
   static inline Double<T> accurate_div(const Double<T> &a, const Double<T> &b);

   explicit operator T() const;
};

//ADDITION

   template<typename T, typename U>
   __cuda_callable__
   inline Double < T > operator+(const Double < T > &A, const U& b);

   template<typename T, typename U>
   __cuda_callable__
   inline Double < T > operator+(const U& b, const Double < T > &A);

   template< typename T >
   __cuda_callable__
   inline Double < T > operator+(const Double < T > &A, const Double < T > &B);

//SUBTRACTION

   template<typename T, typename U>
   __cuda_callable__
   inline Double < T > operator-(const Double < T > &A, const U& b);

   template<typename T, typename U>
   __cuda_callable__
   inline Double < T > operator-(const U& b, const Double < T > &A);

   template< typename T >
   __cuda_callable__
   inline Double < T > operator-(const Double < T > &A, const Double < T > &B);

//MULTIPLICATION

   template<typename T, typename U>
   __cuda_callable__
   inline Double < T > operator*(const Double < T > &A, const U& b);

   template<typename T, typename U>
   __cuda_callable__
   inline Double < T > operator*(const U& b, const Double < T > &A);

   template< typename T >
   __cuda_callable__
   inline Double < T > operator*(const Double < T > &A, const Double < T > &B);

//DIVISION

template<typename T, typename U>
__cuda_callable__
inline Double < T > operator/(const Double < T > &A, const U& b);

template<typename T, typename U>
__cuda_callable__
inline Double < T > operator/(const U& b, const Double < T > &A);

template< typename T >
__cuda_callable__
inline Double < T > operator/(const Double < T > &A, const Double < T > &B);

//-----------------COMPARISON-----------------
//EQUALITY
   template<typename T, typename U>
   __cuda_callable__
   inline bool operator==(const Double<T>&a, const U& b);

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator==(const U& a, const Double<T>&b);

   template< typename T >
   __cuda_callable__
   inline bool operator==(const Double<T>&a, const Double<T>&b);

//LESS OR EQUAL
   template<typename T, typename U>
   __cuda_callable__
   inline bool operator<=(const Double<T>&a, const U& b);

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator<=(const U& a, const Double<T>&b);

   template< typename T >
   __cuda_callable__
   inline bool operator<=(const Double<T>&a, const Double<T>&b);

//GREATER OR EQUAL
   template<typename T, typename U>
   __cuda_callable__
   inline bool operator>=(const Double<T>&a, const U& b);

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator>=(const U& a, const Double<T>&b);

   template< typename T >
   __cuda_callable__
   inline bool operator>=(const Double<T>&a, const Double<T>&b);

//LESS THAN
   template<typename T, typename U>
   __cuda_callable__
   inline bool operator<(const Double<T>&a, const U& b);

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator<(const U& a, const Double<T>&b);

   template< typename T >
   __cuda_callable__
   inline bool operator<(const Double<T>&a, const Double<T>&b);

//GREATER THAN
   template<typename T, typename U>
   __cuda_callable__
   inline bool operator>(const Double<T>&a, const U& b);

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator>(const U& a, const Double<T>&b);

   template< typename T >
   __cuda_callable__
   inline bool operator>(const Double<T>&a, const Double<T>&b);

//NOT EQUAL
   template<typename T, typename U>
   __cuda_callable__
   inline bool operator!=(const Double<T>&a, const U& b);

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator!=(const U& a, const Double<T>&b);

   template< typename T >
   __cuda_callable__
   inline bool operator!=(const Double<T>&a, const Double<T>&b);


//----------------HELP FUNCTIONS------------------

//TODO: put in a common .h file

//TODO: HALF
//ulp chyba pri souctu zpet
template< typename T = double, typename U = double >
__cuda_callable__
inline void split(T value, U& high, U& low);

template< typename T >
__cuda_callable__
inline void zeroDouble( T* d );

template< typename T >
__cuda_callable__
inline T quick_two_sum(T a, T b, T &err);

template< typename T >
__cuda_callable__
inline T quick_two_diff(T a, T b, T &err);

template< typename T >
__cuda_callable__
inline T two_sum(T a, T b, T &err);

template< typename T >
__cuda_callable__
inline T two_diff(T a, T b, T &err);

template< typename T >
__cuda_callable__
inline T two_prod(T a, T b, T &err);

template< typename T >
__cuda_callable__
inline T two_sqr(T a, T &err);

template< typename T > //nearest int
__cuda_callable__
inline T nint(T d);

template< typename T >
__cuda_callable__
inline T aint(T d);


}  // namespace TNL::Arithmetics
#include <TNL/Arithmetics/Double.hpp>

#endif //TNL_Arithmetics_DOUBLE_H
