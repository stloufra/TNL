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
#include <limits>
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

namespace TNL::Arithmetics {

template< typename T = double >
class alignas(2 * sizeof(T)) Double
{
public:
   T data[ 2 ];

   //----------ASSIGN AND COPY----------------

   __cuda_callable__  Double();


   //__cuda_callable__ explicit  Double( const T& );
	__cuda_callable__  Double( const Double< T >&);

   __cuda_callable__ Double(T hi, T lo);

   __cuda_callable__ explicit  Double( int );
   __cuda_callable__ explicit  Double( float rhs);
   __cuda_callable__ explicit  Double( double rhs);


   //template< typename U, typename std::enable_if_t<!std::is_same_v<U, T>, int>>
	//__cuda_callable__ inline Double< T >& operator=( const T& );
	__cuda_callable__ inline Double< T >& operator=( const Double< T >& rhs );
	__cuda_callable__ inline Double< T >& operator=( const float  rhs );
   __cuda_callable__ inline Double< T >& operator=( const double rhs );

   __cuda_callable__ T& operator[]( int idx );
   __cuda_callable__ const T& operator[]( int idx ) const;

   //--------------ADDS AND SUBS-------------
   __cuda_callable__ Double < T > &operator+=(const T& a);
	__cuda_callable__ Double < T > &operator+=(const Double < T > &a);
	__cuda_callable__ Double < T > operator+( const Double < T >& ) const;
   __cuda_callable__ Double < T > operator+( const T& ) const;

   /* double-double + double-double */
   __cuda_callable__
   inline Double < T > add(T a, T b);

   __cuda_callable__
   inline Double < T > ieee_add(const Double< T > &a, const Double< T > &b);

   __cuda_callable__
   inline Double< T > sloppy_add(const Double< T > &a, const Double< T > &b);

   explicit
   operator T() const;
};

   template< typename T >
   __cuda_callable__
   inline Double < T > operator+(const Double < T > &a, T b);

   template<typename T, typename U, typename std::enable_if_t<!std::is_same_v<U, T>, int>>
   __cuda_callable__
   inline Double < T > operator+(const Double < T > &a, U b);

   template< typename T >
   __cuda_callable__
   inline Double < T >  operator+(T a, const Double < T > &b);

   template<typename T, typename U, typename std::enable_if_t<!std::is_same_v<U, T>, int>>
   __cuda_callable__
   inline Double < T > operator+( U b, const Double < T > &a);

   template< typename T >
   __cuda_callable__
   inline Double < T > operator+(const Double < T > &a, const Double < T > &b);

//TODO: RENORMALIZE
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
