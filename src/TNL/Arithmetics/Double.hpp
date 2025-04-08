// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

/***
 * Authors:
 * Oberhuber Tomas, tomas.oberhuber@fjfi.cvut.cz
 * Stloukal Frantisek, fstlouka@cern.ch
 */
#ifndef TNL_Arithmetics_DOUBLE_HPP
#define TNL_Arithmetics_DOUBLE_HPP

#pragma once

#include "Double.h"
#include <TNL/Assert.h>


namespace TNL::Arithmetics
{



	template< typename T >
   __cuda_callable__
	Double< T >::Double()
   {
   	zeroDouble( data );
	}

   template< typename T >
   __cuda_callable__ Double< T >::Double(T hi, T lo)
	{
	   data[0] = hi;
	   data[1] = lo;
	 }

	 template< typename T >
   __cuda_callable__
	Double< T >::Double( int value )
   {
   	data[ 0 ] = static_cast<T>(value);
   	data[ 1 ] = 0.0F;
	}

	template< typename T >
   __cuda_callable__
    Double< T >::Double( float rhs)
   {
	   if constexpr ( std::is_same_v< T, float >)
	   {
	      data[ 0 ] = rhs;
	      data[ 1 ] = 0.0F;
	   }
	   else
	   {
         data[ 0 ] = static_cast<T>(rhs);
	      data[ 1 ] = 0.0;
	   }

	}

   template< typename T >
   __cuda_callable__
    Double< T >::Double( double rhs)
	{
	   if constexpr ( std::is_same_v< T, float >)
	   {
	      T rhs_lo;
	      T rhs_hi;
	      split(rhs, rhs_hi, rhs_lo);
	      data[ 0 ] = rhs_hi;
	      data[ 1 ] = rhs_lo;
	   }
	   else
	   {
	      data[ 0 ] = rhs;
	      data[ 1 ] = 0.0;
	   }
	}

   template< typename T >
   __cuda_callable__
   Double< T >::Double( const Double< T >& other )
   {
      this-> data[ 0 ] = other[ 0 ];
      this-> data[ 1 ] = other[ 1 ];
   }

   template< typename T >
   __cuda_callable__
   T& Double< T >::operator[]( int idx )
   {
      TNL_ASSERT_GE( idx, 0, "Can't access element of TNL::Double<T> at index lower than 0.");
      TNL_ASSERT_LE( idx, 1, "Can't access element of TNL::Double<T> at index higher than 1.");
      return data[ idx ];
   }

   template< typename T >
   __cuda_callable__
   const T& Double< T >::operator[]( int idx ) const
   {
      TNL_ASSERT_GE( idx, 0, "Can't access element of TNL::Double<T> at index lower than 0.");
      TNL_ASSERT_LE( idx, 1, "Can't access element of TNL::Double<T> at index higher than 1.");
      return data[ idx ];
   }

//--------------ADDS-------------

   template< typename T>
   template< typename U >
   __cuda_callable__
   inline Double < T > &Double < T >::operator+=(const U& a)
   {
	   if constexpr ( std::is_same_v< T, float > && std::is_same_v< U, double >)
	   {
         Double<T> A(a);
         *this += A;
         return *this;
      }
      else if constexpr ( std::is_same_v< U, float > && std::is_same_v< T, double >) //todo everywhere
      {
         T s1;
         T s2;
         T A = static_cast<T>( a );
         s1 = two_sum(data[0], A, s2);
         s2 += data[1];
         data[0] = quick_two_sum(s1, s2, data[1]);
         return *this;
      }
	   else
      {
         T s1;
         T s2;
	      s1 = two_sum(data[0], a, s2);
	      s2 += data[1];
	      data[0] = quick_two_sum(s1, s2, data[1]);
	      return *this;
      }
   }

   template< typename T >
   __cuda_callable__
   inline Double < T > &Double < T >::operator+=(const Double < T > &A)
   {
	      #ifndef ARITHMETICS_IEEE_ADD
	         T s;
	         T e;
	         s = two_sum(this->data[0], A.data[0], e);
	         e += this->data[1];
	         e += A.data[1];
	         this->data[0] = quick_two_sum(s, e, this->data[1]);
	         return *this;
	      #else
	         T s1, s2, t1, t2;
	         s1 = two_sum(this->data[0], a.data[0], s2);
	         t1 = two_sum(this->data[1], a.data[1], t2);
	         s2 += t1;
	         s1 = quick_two_sum(s1, s2, s2);
	         s2 += t2;
	         this->data[0] = quick_two_sum(s1, s2, this->data[1]);
	         return *this;
	      #endif
	}

   template< typename T >
   __cuda_callable__
   inline Double < T > Double<T>::add(T a, T b)
   {
      T s;
      T e;
	   s = two_sum(a, b, e);
	   return Double < T > (s, e);
   }

   template< typename T >
   __cuda_callable__
   inline Double < T > Double<T>::ieee_add(const Double< T > &a, const Double< T > &b)
   {
	   T s1;
	   T s2;
	   T t1;
	   T t2;

	   s1 = two_sum(a[0], b[0], s2);
	   t1 = two_sum(a[1], b[1], t2);
	   s2 += t1;
	   s1 = quick_two_sum(s1, s2, s2);
	   s2 += t2;
	   s1 = quick_two_sum(s1, s2, s2);
	   return Double < T > (s1, s2);
   }

   template< typename T >
   __cuda_callable__
   inline Double< T > Double<T>::sloppy_add(const Double< T > &a, const Double< T > &b) {
	   T s;
	   T e;

	   s = two_sum(a[0], b[0], e);
	   e += (a[1] + b[1]);
	   s = quick_two_sum(s, e, e);
	   return Double < T > (s, e);
	}

// end of methods begin of functions

   template< typename T, typename U >
   __cuda_callable__
   inline Double< T > operator+(const Double< T > &A, const U& b) {
	   if constexpr ( std::is_same_v< T, float > && std::is_same_v< U, double >)
	   {
	      Double<T> B(static_cast<T>(b));
	      return A + B;
	   }
	   else if constexpr ( std::is_same_v< U, float > && std::is_same_v< T, double >)
	   {
	      T s1;
	      T s2;
	      T B = static_cast<T>(b);
	      s1 = two_sum(A[0], B, s2);
	      s2 += A[1];
	      s1 = quick_two_sum(s1, s2, s2);
	      return Double< T >(s1, s2);
	   }
	   else
	   {
	      T s1;
	      T s2;
	      s1 = two_sum(A[0], b, s2);
	      s2 += A[1];
	      s1 = quick_two_sum(s1, s2, s2);
	      return Double< T >(s1, s2);
	   }
	}


   template< typename T, typename U >
   __cuda_callable__
   inline Double< T > operator+(const U& b, const Double< T > &A) {
	   return (A + b);
	}


   template< typename T >
   __cuda_callable__
   inline Double< T > operator+(const Double< T > &A, const Double< T > &B) {
	   #ifndef ARITHMETICS_IEEE_ADD
	   return Double< T >::sloppy_add(A, B);
	   #else
	   return Double< T >::ieee_add(A, B);
	   #endif
	}

//-----------------SUBS---------------

   template< typename T >
   template< typename U>
   __cuda_callable__
   inline Double< T > &Double<T>::operator-=(const U& a) {
	   if constexpr ( std::is_same_v< T, float > && std::is_same_v< U, double >)
	   {
	      Double<T> A(static_cast<T>(a));
	      *this -= A;
	      return *this;
	   }
	   else if constexpr ( std::is_same_v< U, float > && std::is_same_v< T, double >)
	   {
	      T s1;
	      T s2;
	      T A = static_cast<T>( a );
	      s1 = two_diff(this->data[0], A, s2);
	      s2 += this->data[1];
	      this->data[0] = quick_two_sum(s1, s2, this->data[1]);
	      return *this;
	   }
	   else{
	      T s1;
	      T s2;
	      s1 = two_diff(this->data[0], a, s2);
	      s2 += this->data[1];
	      this->data[0] = quick_two_sum(s1, s2, this->data[1]);
	      return *this;
	   }
   }

template< typename T >
   __cuda_callable__
   inline Double< T > &Double<T>::operator-=(const Double<T> &A) {
	      #ifndef ARITHMETICS_IEEE_ADD
	         T s;
	         T e;
	         s = two_diff(this->data[0], A[0], e);
	         e += this->data[1];
	         e -= A[1];
	         this->data[0] = quick_two_sum(s, e, this->data[1]);
	         return *this;
	      #else
	         T s1, s2, t1, t2;
	         s1 = two_diff(this->data[0], A[0], s2);
	         t1 = two_diff(this->data[1], A[1], t2);
	         s2 += t1;
	         s1 = quick_two_sum(s1, s2, s2);
	         s2 += t2;
	         this->data[0] = quick_two_sum(s1, s2, this->data[1]);
	         return *this;
	      #endif
	   }

   template< typename T, typename U>
   __cuda_callable__
   inline Double< T > operator-(const Double< T > &A, const U& b) {
	   if constexpr ( std::is_same_v< T, float > && std::is_same_v< U, double >)
	   {
	      Double<T> B(static_cast<T>(b));
	      return A - B;
	   }
	   else if constexpr ( std::is_same_v< U, float > && std::is_same_v< T, double >)
	   {
	      T s1;
	      T s2;
	      T B = static_cast<T>(b);
	      s1 = two_diff(A[0], B, s2);
	      s2 += A[1];
	      s1 = quick_two_sum(s1, s2, s2);
	      return Double< T >(s1, s2);
	   }
	   else{
	      T s1;
	      T s2;
	      s1 = two_diff(A[0], b, s2);
	      s2 += A[1];
	      s1 = quick_two_sum(s1, s2, s2);
	      return  Double< T >(s1, s2);
	   }
   }

template< typename T >
   __cuda_callable__
   inline Double< T > operator-(const Double< T > &A, const Double< T > &B) {
	   #ifndef ARITHMETICS_IEEE_ADD
	      T s;
	      T e;
	      s = two_diff(A[0], B[0], e);
	      e += A[1];
	      e -= B[1];
	      s = quick_two_sum(s, e, e);
	   return  Double< T >(s, e);
	   #else
	      T s1, s2, t1, t2;
	      s1 = two_diff(A[0], B[0], s2);
	      t1 = two_diff(A[1], B[1], t2);
	      s2 += t1;
	      s1 = quick_two_sum(s1, s2, s2);
	      s2 += t2;
	      s1 = quick_two_sum(s1, s2, s2);
	   return  Double< T >(s1, s2);
	   #endif
	}


template< typename T, typename U>
   __cuda_callable__
   inline Double< T >  operator-(const U& b, const Double<T> &A) {
	      return(A-b);
	}

template< typename T >
   inline  __cuda_callable__ Double<T> Double<T>::operator-() const {
      return Double<T>(-this->data[0], -this->data[1]);
   }


//-----------------MULT---------------

   template< typename T >
   template< typename U>
   __cuda_callable__
   inline Double< T > &Double<T>::operator*=(const U& a) {
	   if constexpr ( std::is_same_v< T, float > && std::is_same_v< U, double >)
	   {
	      Double<T> A(static_cast<T>(a));
	      *this *= A;
	      return *this;
	   }
	   else if constexpr ( std::is_same_v< U, float > && std::is_same_v< T, double >)
	   {
	      T p1;
	      T p2;
	      T A = static_cast<T>( a );
	      p1 = two_prod(data[0], A, p2);
	      p2 += data[1] * A;
	      data[0] = quick_two_sum(p1, p2, data[1]);
	      return *this;
	   }
	   else{
	      T p1;
	      T p2;
	      p1 = two_prod(data[0], a, p2);
	      p2 += data[1] * a;
	      data[0] = quick_two_sum(p1, p2, data[1]);
	      return *this;
	   }
	}

template< typename T >
   __cuda_callable__
   inline Double< T > &Double<T>::operator*=(const Double<T> &A) {
      T p1;
      T p2;
      p1 = two_prod(this->data[0], A[0], p2);
      p2 += A[1] * this->data[0];
      p2 += A[0] * this->data[1];

      this->data[0] = quick_two_sum(p1, p2, this->data[1]);
      return *this;
  }

   template< typename T, typename U>
   __cuda_callable__
   inline Double< T > operator*(const Double< T > &A, const U& b) {
	   if constexpr ( std::is_same_v< T, float > && std::is_same_v< U, double >)
	   {
	      Double<T> B(static_cast<T>(b));
	      return A * B;
	   }
	   else if constexpr ( std::is_same_v< U, float > && std::is_same_v< T, double >)
	   {
	      T p1;
	      T p2;
	      T B = static_cast<T>(b);
	      p1 = two_prod(A[0], B, p2);
	      p2 += A[1] * B;
	      p1 = quick_two_sum(p1, p2, p2);
	      return Double< T >(p1, p2);
	   }
	   else{
	      T p1;
	      T p2;
	      p1 = two_prod(A[0], b, p2);
	      p2 += (A[1] * b);
	      p1 = quick_two_sum(p1, p2,p2);
	      return Double< T >(p1, p2);
	   }
	}



template< typename T >
   __cuda_callable__
   inline Double< T > operator*(const Double< T > &A, const Double< T > &B) {
      T p1;
	   T p2;

	   p1 = two_prod(A[0], B[0], p2);
	   p2 += (A[0] * B[1] + A[1] * B[0]);
	   p1 = quick_two_sum(p1, p2, p2);
	   return Double< T >(p1, p2);

	}


template< typename T, typename U>
   __cuda_callable__
   inline Double< T >  operator*(const U& b, const Double<T> &A) {
	      return(A*b);
	}

//-----------------DIVISION---------------

template< typename T >
template< typename U>
   __cuda_callable__
   inline Double< T > &Double<T>::operator/=(const U& a) {
	   *this = *this / a;
	   return *this;
	}

template< typename T >
   __cuda_callable__
   inline Double< T > &Double<T>::operator/=(const Double<T> &A) {
	   *this = *this / A;
	   return *this;
	}

   template< typename T, typename U>
   __cuda_callable__
   inline Double< T > operator/(const Double< T > &A, const U& b) {
	   if constexpr ( std::is_same_v< T, float > && std::is_same_v< U, double >)
	   {
	      Double<T> B(static_cast<T>(b));
	      return A / B;
	   }
	   else if constexpr ( std::is_same_v< U, float > && std::is_same_v< T, double >)
	   {
	      T q1;
	      T q2;
	      T p1;
	      T p2;
	      T s;
	      T e;
	      Double< T > r;

	      T B = static_cast<T>(b);
	      q1 = A[0] / B;

	      p1 = two_prod(q1, B, p2);
	      s = two_diff(A[0], p1, e);
	      e += A[1];
	      e -= p2;

	      q2 = (s + e) / B;

	      r[0] = quick_two_sum(q1, q2, r[1]);
	      return r;
	   }
	   else{
	      T q1;
	      T q2;
	      T p1;
	      T p2;
	      T s;
	      T e;
	      Double< T > r;

	      q1 = A[0] / b;

	      p1 = two_prod(q1, b, p2);
	      s = two_diff(A[0], p1, e);
	      e += A[1];
	      e -= p2;

	      q2 = (s + e) / b;

	      r[0] = quick_two_sum(q1, q2, r[1]);
	      return r;
	   }
	}

template< typename T >
   __cuda_callable__
   Double<T> Double<T>::sloppy_div(const Double<T> &A, const Double<T> &B)
	{
	    T s1;
	    T s2;
	    T q1;
	    T q2;

	    q1 = A[0] / B[0];  /* approximate quotient */


      Double<T> r = B * q1; /* compute  this - q1 * dd */
      s1 = two_diff(A[0], r[0], s2);
      s2 -= r[1];
      s2 += A[1];

      /* get next approximation */
      q2 = (s1 + s2) / B[0];

      /* renormalize */
      r[0] = quick_two_sum(q1, q2, r[1]);
      return r;
	}

   template< typename T >
   __cuda_callable__
   Double<T> Double<T>::accurate_div(const Double<T> &A, const Double<T> &B)
	{
	   T q1;
	   T q2;
	   T q3;

      q1 = A[0] / B[0];  /* approximate quotient */

      Double<T> r = A - q1 * B;

      q2 = r[0] / B[0];
	   r -= (q2 * B);

      q3 = r[0] / B[0];

      q1 = quick_two_sum(q1, q2, q2);

     // r = Double<T>(q1, q2) + q3;
      return  Double<T>(q1, q2) + q3;
	}


template< typename T >
   __cuda_callable__
   inline Double< T > operator/(const Double< T > &A, const Double< T > &B)
	{
   #ifdef ARITHMETICS_SLOPPY_DIV
      return Double< T >::sloppy_div(A, B);
   #else
      return Double< T >::accurate_div(A, B);
   #endif

	}


template< typename T, typename U>
   __cuda_callable__
   inline Double< T >  operator/(const U& b, const Double<T> &A) {
	   return(A/b);
	}


//-----------------EQUALITY-----------------
   template<typename T, typename U>
   __cuda_callable__
   inline bool operator==(const Double<T>&A, const U& b)
	{
	   if constexpr ( std::is_same_v< T, float > && std::is_same_v< U, double >)
	   {
	      Double<T> B(b);
	      return A == B;
	   }
      else
      {
         return (A[0] == b && A[1] == 0);
      }
	}

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator==(const U& a, const Double<T>&B)
	{
	   return (B == a);
	}

   template< typename T >
   __cuda_callable__
   inline bool operator==(const Double<T>&A, const Double<T>&B)
	{
	   return(A[0] == B[0] && A[1] == B[1]);
	}

//LESS OR EQUAL TO

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator<=(const Double<T>&A, const U& b)
	{
	    if constexpr ( std::is_same_v< T, float > && std::is_same_v< U, double >)
	   {
	      Double<T> B(b);
	      return A <= B;
	   }
      else
      {
         return (A[0] < b || (A[0] == b && A[1] <= 0.0F));
      }
	}

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator<=(const U& a, const Double<T>&B)
	{
	   return B <= a;
	}

   template< typename T >
   __cuda_callable__
   inline bool operator<=(const Double<T>&A, const Double<T>&B)
	{
	   return (A[0] < B[0] || (A[0] == B[0] && A[1] <= B[1]));
	}

//GREATER OR EQUAL

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator>=(const Double<T>&A, const U& b)
	{
	   if constexpr ( std::is_same_v< T, float > && std::is_same_v< U, double >)
	   {
	      Double<T> B(b);
	      return A >= B;
	   }
      else
      {
         return (A[0] > b || (A[0] == b && A[1] >= 0.0F));
      }
	}

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator>=(const U& a, const Double<T>&B)
	{
	   return B >= a;
	}

   template< typename T >
   __cuda_callable__
   inline bool operator>=(const Double<T>&A, const Double<T>&B)
	{
	   return (A[0] > B[0] || (A[0] == B[0] && A[1] >= B[1]));
	}

//LESS THAN

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator<(const Double<T>&A, const U& b)
	{
      if constexpr ( std::is_same_v< T, float > && std::is_same_v< U, double >)
	   {
	      Double<T> B(b);
	      return A <= B;
	   }
      else
      {
         return (A[0] < b || (A[0] == b && A[1] < 0.0F));
      }
	}

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator<(const U& a, const Double<T>&B)
	{
	   return B < a;
	}

   template< typename T >
   __cuda_callable__
   inline bool operator<(const Double<T>&A, const Double<T>&B)
	{
	   return (A[0] < B[0] || (A[0] == B[0] && A[1] < B[1]));
	}

//GREATER THAN

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator>(const Double<T>&A, const U& b)
	{
	   if constexpr ( std::is_same_v< T, float > && std::is_same_v< U, double >)
	   {
	      Double<T> B(b);
	      return A > B;
	   }
      else {
         return (A[0] > b || (A[0] == b && A[1] > 0.0F));
      }
	}

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator>(const U& a, const Double<T>&B)
	{
	   return B > a;
	}

   template< typename T >
   __cuda_callable__
   inline bool operator>(const Double<T>&A, const Double<T>&B)
	{
	   return (A[0] > B[0] || (A[0] == B[0] && A[1] > 0.0F));
	}

//NOT EQUAL

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator!=(const Double<T>&A, const U& b)
	{
	   if constexpr ( std::is_same_v< T, float > && std::is_same_v< U, double >)
	   {
	      Double<T> B(b);
	      return A != B;
	   }
      else
      {
         return (A[0] != b || A[1] != 0.0F);
      }
	}

   template<typename T, typename U>
   __cuda_callable__
   inline bool operator!=(const U& a, const Double<T>&B)
	{
	   return B != a;
	}

   template< typename T >
   __cuda_callable__
   inline bool operator!=(const Double<T>&A, const Double<T>&B)
	{
	   return (A[0] != B[0] || (A[0] == B[0] && A[1] != 0.0F));
	}

//-----------------TRANSCENDENTAL-------------------

//SQR AND NPOWER

   template< typename T >
   __cuda_callable__
   inline Double<T> sqr(const Double<T>& A)
   {
      T p1;
      T p2;
      T s1;
      T s2;
      p1 =two_sqr(A[0], p2);
      p2 += 2.0F * A[0] * A[1];
      p2 += A[1] * A[1];
	   s1 = quick_two_sum(p1, p2, s2);
      return Double<T>(s1, s2);
   }

   template<typename T, typename U>
   __cuda_callable__
   inline Double<T> sqr(const U& a)
   {
	   if constexpr ( std::is_same_v< T, float > && std::is_same_v< U, double >)
	   {
         Double<T> B(a);
	      return sqr(B);
	   }
	   else
	   {
	      T p1;
	      T p2;
	      p1 = two_sqr(a, p2);
	      return Double<T>(p1, p2);
	   }
   }


//TODO: pow to double need log()

template< typename T >
   __cuda_callable__
   inline Double<T> npwr(const Double<T> &A, int n) {

	   if (n == 0) {
	      if (A.is_zero()) {
	         Double<T>::error("(Double<T>::npwr): Invalid argument.");
	         return Double<T>::_nan();
	      }
	      return 1.0F;
	   }

	   Double<T> r = A;
	   Double<T> s = 1.0F;
	   int N = std::abs(n);

	   if (N > 1) {
	      /* Use binary exponentiation */
	      while (N > 0) {
	         if (N % 2 == 1) {
	            s *= r;
	         }
	         N /= 2;
	         if (N > 0)
	            r = sqr(r);
	      }
	   } else {
	      s = r;
	   }

	   /* Compute the reciprocal if n is negative. */
	   if (n < 0)
	      return (1.0F / s);

	   return s;
	}

//SQRT AND NROOT
template< typename T >
   __cuda_callable__
   inline Double<T> sqrt(const Double<T> &A) {
	   /* Strategy:  Use Karp's trick:  if x is an approximation
              to sqrt(a), then

                 sqrt(a) = a*x + [a - (a*x)^2] * x / 2   (approx)

              The approximation is accurate to twice the accuracy of x.
              Also, the multiplication (a*x) and [-]*x can be done with
              only half the precision.
           */

	   if (A.is_zero())
	      return 0.0F;

	   if (A.is_negative()) {
	      Double<T>::error("(Double<T>::sqrt): Negative argument.");
	      return Double<T>::_nan();
	   }

	   T x = 1.0F / std::sqrt(A[0]);
	   T ax = A[0] * x;
	   return Double<T>::add(ax, (A - sqr<T,T>(ax))[0] * (x * 0.5F));
	}

/* Computes the square root of a U d in Double<T> precision.
   NOTE: d must not be negative.                                   */
template< typename T, typename U >
   __cuda_callable__
   inline Double<T> sqrt(U d) {
	   return sqrt(Double<T>(d));
	}

/* Computes the n-th root of the Double<T> number A.
   NOTE: n must be a positive integer.
   NOTE: If n is even, then A must not be negative.  */
template< typename T>
   __cuda_callable__
   inline Double<T> nroot(const Double<T> &A, int n) {
	   /* Strategy:  Use Newton iteration for the function

                   f(x) = x^(-n) - a

              to find its root a^{-1/n}.  The iteration is thus

                   x' = x + x * (1 - a * x^n) / n

              which converges quadratically.  We can then find
             a^{1/n} by taking the reciprocal.
           */

	   if (n <= 0) {
	      Double<T>::error("(Double<T>::nroot): N must be positive.");
	      return Double<T>::_nan();
	   }

	   if (n%2 == 0 && A.is_negative()) {
	      Double<T>::error("(Double<T>::nroot): Negative argument.");
	      return Double<T>::_nan();
	   }

	   if (n == 1) {
	      return A;
	   }
	   if (n == 2) {
	      return sqrt(A);
	   }

	   if (A.is_zero())
	      return 0.0F;

	   /* Note  a^{-1/n} = exp(-log(a)/n) */
	   Double<T> r = abs(A);
	   Double<T> x = std::exp(-std::log(r[0]) / n);

	   /* Perform Newton's iteration. */
	   x += x * (1.0F - r * npwr(x, n)) / static_cast<T>(n);
	   if (A[0] < 0.0F)
	      x = -x;
	   return 1.0F/x;
	}

   template< typename T >
   __cuda_callable__ Double<T> pow(const Double<T> &A, const Double<T> &B)
   {
     return exp(B * log(A));
   }

   template< typename T >
   __cuda_callable__ Double<T> pow(const Double<T> &A, const int n)
	{
	   return npwr(A, n);
	}

   template< typename T >
   __cuda_callable__
   inline Double<T> operator^(const Double<T>& A, const int n)
	{
       return npwr(A, n);
	}

   template< typename T >
   __cuda_callable__
   inline Double<T> operator^(const Double<T>& A, const Double<T>& B)
	{
	   return pow(A, B);
	}
// EXP AND LOG

   template< typename T >
   __cuda_callable__
   Double<T> exp(const Double<T> &A) {
     /* Strategy:  We first reduce the size of x by noting that

             exp(kr + m * log(2)) = 2^m * exp(r)^k

        where m and k are integers.  By choosing m appropriately
        we can make |kr| <= log(2) / 2 = 0.347.  Then exp(r) is
        evaluated using the familiar Taylor series.  Reducing the
        argument substantially speeds up the convergence.       */

     const T k = 512.0F;
     const T inv_k = 1.0F / k;

      if constexpr ( std::is_same_v< T, double >) {
         if (A[0] <= -709.0F) return 0.0F;
      }
      else if constexpr (std::is_same_v< T, float>) {
         if (A[0] <= -88.0F) return 0.0F;
      }

      if constexpr ( std::is_same_v< T, double > ) {
      if (A[0] >= 709.0F) return Double<T>::_inf();
      }
      else if constexpr (std::is_same_v< T, float>) {
         if (A[0] >= 88.0F)  return Double<T>::_inf();
      }

     if (A.is_zero())
       return 1.0F;

     if (A.is_one())
       return Double<T>::_e();

     T m = std::floor(A[0] / Double<T>::_log2()[0] + 0.5F);
     Double<T> r = mul_pwr2(A - Double<T>::_log2() * m, inv_k);
     Double<T> s;
     Double<T> t;
     Double<T> p;

     p = sqr(r);
	  constexpr T multFact = 0.5F;
     s = r + mul_pwr2(p, multFact);
     p *= r;
     t = p * Double<T>::_inv_factor(0);

     int i = 0;
     do {
       s += t;
       p *= r;
       ++i;
       t = p * Double<T>::_inv_factor(i);
     } while (std::abs(to_T(t)) > inv_k * Double<T>::_eps() && i < 5); //Taylor series loop

     s += t;

	   constexpr T multFact2 = 2.0F;
     s = mul_pwr2(s, multFact2) + sqr(s);
     s = mul_pwr2(s, multFact2) + sqr(s);
     s = mul_pwr2(s, multFact2) + sqr(s);
     s = mul_pwr2(s, multFact2) + sqr(s);
     s = mul_pwr2(s, multFact2) + sqr(s);
     s = mul_pwr2(s, multFact2) + sqr(s);
     s = mul_pwr2(s, multFact2) + sqr(s);
     s = mul_pwr2(s, multFact2) + sqr(s);
     s = mul_pwr2(s, multFact2) + sqr(s); //because of k = 512.0 = 2^9 todo look into k=32/64
     s += 1.0F;

     return ldexp(s, static_cast<int>(m));
   }

   template< typename T >
   __cuda_callable__
   Double<T> log(const Double<T> &A)
	{
	   /* Strategy.  The Taylor series for log converges much more
              slowly than that of exp, due to the lack of the factorial
              term in the denominator.  Hence this routine instead tries
              to determine the root of the function

                  f(x) = exp(x) - a

              using Newton iteration.  The iteration is given by

                  x' = x - f(x)/f'(x)
                     = x - (1 - a * exp(-x))
                     = x + a * exp(-x) - 1.

              Only one iteration is needed, since Newton's iteration
              approximately doubles the number of digits per iteration. */

	   if (A.is_one()) {
	      return 0.0F;
	   }

	   if (A[0] <= 0.0F) {
	      Double<T>::error("(Double<T>::log): Non-positive argument.");
	      return Double<T>::_nan();
	   }

	   Double<T> X = std::log(A[0]);   /* Initial approximation */

	   X = X + A * exp(-X) - 1.0F;
	   return X;
	}

   template< typename T >
   __cuda_callable__
   Double<T> log10(const Double<T> &A)
	{
	   return log(A) / Double<T>::_log10();
	}



//-----------------CHECKS-------------------


   template< typename T >
   __cuda_callable__
   void Double<T>::error(const char *msg)
   {
	   if (msg == nullptr) msg="";

	   #ifdef __CUDA_ARCH__
	   printf("ERROR: %s\n", msg);
	   assert(false);
	   #else
	   throw std::runtime_error(std::string("ERROR: ") + msg);
	   #endif
   }


   template< typename T >
   __cuda_callable__
   inline bool Double<T>::is_zero() const
   {
	      return (data[0] == 0.0F);
   }

   template< typename T >
   __cuda_callable__
   inline bool Double<T>::is_one() const
   {
	      return (data[0] == 1.0F && data[1] == 0.0F);
   }

   template< typename T >
   __cuda_callable__
   inline bool Double<T>::is_positive() const
   {
	      return (data[0] > 0.0F);
   }

   template< typename T >
   __cuda_callable__
   inline bool Double<T>::is_negative() const
   {
	      return (data[0] < 0.0F);
   }

   template< typename T >
   __cuda_callable__
   inline bool Double<T>::is_nan() const
	{
	   return (std::isnan(this->data[0]) || std::isnan(this->data[1]));
	}

   template< typename T >
  __cuda_callable__
   inline bool Double<T>::is_inf() const
	{
	   return (std::isinf(this->data[0]) || std::isinf(this->data[1]));
	}
   template< typename T >
   __cuda_callable__
   inline Double<T> abs(const Double<T> &A)
   {
	      return (A[0] < 0.0F) ? -A : A;
   }




//----------------HELP FUNCTIONS------------------


 template< typename T >
   __cuda_callable__
 inline T to_T(const Double<T> &A) {
         return A[0];
 }

template< typename T >
   __cuda_callable__
 inline int to_int(const Double<T> &A) {
         return static_cast<int>(A[0]);
 }

// Double<T> * (2.0 ^ exp)
template< typename T >
   __cuda_callable__
   Double<T> ldexp(const Double<T> &A, int exp) {
  return Double<T>(std::ldexp(A[0], exp), std::ldexp(A[1], exp));
}

// Double<T> * double,  where double is a power of 2.
template< typename T >
   __cuda_callable__
   Double<T> mul_pwr2(const Double<T> &A, T b) {
  return Double<T>(A[0] * b, A[1] * b);
}

 template< typename T >
   __cuda_callable__
inline Double<T> floor(const Double<T> &A) {
	   T hi = std::floor(A[0]);
	   T lo = 0.0F;

	   if (hi == A[0]) {
	      lo = std::floor(A[1]);
	      hi = quick_two_sum(hi, lo, lo);
	   }

	   return Double<T>(hi, lo);
	}

 template< typename T >
   __cuda_callable__
inline Double<T> ceil(const Double<T> &A) {
	   T hi = std::ceil(A[0]);
	   T lo = 0.0F;

	   if (hi == A[0]) {
	      lo = std::ceil(A[1]);
	      hi = quick_two_sum(hi, lo, lo);
	   }

	   return Double<T>(hi, lo);
	}

template< typename T >
  Double<T>::operator T() const
   {
      return data[ 0 ];
   }


   template< typename T >
   inline __cuda_callable__
   void zeroDouble( T* d ){

      d[0] = 0.0F;
      d[1] = 0.0F;

   }

   template< typename T , typename U >
   inline __cuda_callable__
   void split(T value, U& high, U& low)
    {

	      if constexpr ( std::is_same_v< T, double >)
	      {
	         U temp;
	         if (value> DOUBLE_SPLIT_THRESH || value< -DOUBLE_SPLIT_THRESH) {
	            value*= 3.7252902984619140625e-09;  // 2^-28 std::numlims
	            temp = DOUBLE_SPLITTER * value;
	            high= temp - (temp - value);
	            low = value- high;
	            high*= 268435456.0;          // 2^28
	            low *= 268435456.0;          // 2^28
	         } else {
	            temp = DOUBLE_SPLITTER * value;
	            high= temp - (temp - value);
	            low = value- high;
	         }
	      }
	      else if constexpr( std::is_same_v< T, float >)
	      {
	         U temp;
	         if (value> FLOAT_SPLIT_THRESH || value< -FLOAT_SPLIT_THRESH) {
	            value*= 1.220703125e-04F;     // 2^-13
	            temp = FLOAT_SPLITTER * value;
	            high= temp - (temp - value);
	            low = value- high;
	            high*= 8192.0F;          // 2^13
	            low *= 8192.0F;          // 2^13
	         } else {
	            temp = FLOAT_SPLITTER * value;
	            high= temp - (temp - value);
	            low = value- high;
	         }
	      }

	      //TODO: HALF
   }

   template< typename T >
    __cuda_callable__
   inline T quick_two_sum(T a, T b, T &err)
   {
	      T s = a + b;
	      err = b - (s - a);
	      return s;
   }

   template< typename T >
    __cuda_callable__
   inline T quick_two_diff(T a, T b, T &err)
   {
	      T s = a - b;
	      err = (a - s) - b;
	      return s;
   }

   template< typename T >
    __cuda_callable__
   inline T two_sum(T a, T b, T &err)
   {
	      T s = a + b;
	      T bb = s - a;
	      err = (a - (s - bb)) + (b - bb);
	      return s;
   }

   template< typename T >
    __cuda_callable__
   inline T two_diff(T a, T b, T &err)
   {
	      T s = a - b;
	      T bb = s - a;
	      err = (a - (s - bb)) - (b + bb);
	      return s;
   }

   template< typename T >
   __cuda_callable__
   inline T two_prod(T a, T b, T &err)
   {
	      T a_hi;
	      T a_lo;
	      T b_hi;
	      T b_lo;
	      T p = a * b;
	      split(a, a_hi, a_lo);
	      split(b, b_hi, b_lo);
	      err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
	      return p;
   }

   template< typename T >
   __cuda_callable__
   inline T two_sqr(T a, T &err)
   {
	      T hi;
	      T lo;
	      T q = a * a;
	      split(a, hi, lo);
	      err = ((hi * hi - q) + 2.0F * hi * lo) + lo * lo;
	      return q;
   }

   template< typename T >
   __cuda_callable__
   inline T nint(T d)
   {
	      if (d == std::floor(d))
	         return d;
	      return std::floor(d + 0.5F);
   }

   template< typename T >
   __cuda_callable__
   inline T aint(T d)
   {
	      return (d >= 0.0F) ? std::floor(d) : std::ceil(d);
   }

// I/O functions

   template< typename T >
   std::ostream &operator<<(std::ostream &os, const Double<T> &DD) {
     bool showpos = (os.flags() & std::ios_base::showpos) != 0;
     bool uppercase =  (os.flags() & std::ios_base::uppercase) != 0;
     return os << DD.to_string(os.precision(), os.width(), os.flags(),
         showpos, uppercase, os.fill());
   }

   template< typename T >
  __cuda_callable__
    std::string Double<T>::to_string(
        int precision,
        int width,
        std::ios_base::fmtflags fmt,
        bool showpos,
        bool uppercase ,
        char fill
    ) const {

     std::string s;
     bool fixed = (fmt & std::ios_base::fixed) != 0;
     bool sgn = true;
     int i, e = 0;

     if (this->is_nan()) {
       s = uppercase ? "NAN" : "nan";
       sgn = false;
     } else {
       if (*this < 0.0F)
         s += '-';
       else if (showpos)
         s += '+';
       else
         sgn = false;

       if (this->is_inf()) {
         s += uppercase ? "INF" : "inf";
       } else if (this -> is_zero()) {
         /* Zero case */
         s += '0';
         if (precision > 0) {
           s += '.';
           s.append(precision, '0');
         }
       } else {
         /* Non-zero case */
         int off = (fixed ? (1 + to_int(floor(log10(abs(*this))))) : 1);
         int d = precision + off;

         int d_with_extra = d;
         if(fixed)
           d_with_extra = std::max(60, d); // longer than the max accuracy for DD

         // highly special case - fixed mode, precision is zero, abs(*this) < 1.0
         // without this trap a number like 0.9 printed fixed with 0 precision prints as 0
         // should be rounded to 1.
         if(fixed && (precision == 0) && (abs(*this) < 1.0F)){
           if(abs(*this) >= 0.5F)
              s += '1';
           else
              s += '0';

           return s;
         }

         // handle near zero to working precision (but not exactly zero)
         if (fixed && d <= 0) {
           s += '0';
           if (precision > 0) {
             s += '.';
             s.append(precision, '0');
           }
         } else { // default

           char *t; //  = new char[d+1];
           int j;

           if(fixed){
            t = new char[d_with_extra+1];
            to_digits(t, e, d_with_extra);
           }
           else{
            t = new char[d+1];
            to_digits(t, e, d);
           }

           if (fixed) {
             // fix the string if it's been computed incorrectly
             // round here in the decimal string if required
             round_string(t, d + 1 , &off);

             if (off > 0) {
               for (i = 0; i < off; i++) s += t[i];
               if (precision > 0) {
                 s += '.';
                 for (j = 0; j < precision; j++, i++) s += t[i];
               }
             } else {
               s += "0.";
               if (off < 0) s.append(-off, '0');
               for (i = 0; i < d; i++) s += t[i];
             }
           } else {
             s += t[0];
             if (precision > 0) s += '.';

             for (i = 1; i <= precision; i++)
               s += t[i];

           }
         delete [] t;
         }
       }

       // trap for improper offset with large values
       // without this trap, output of values of the for 10^j - 1 fail for j > 28
       // and are output with the point in the wrong place, leading to a dramatically off value
       if(fixed && (precision > 0)){
         // make sure that the value isn't dramatically larger
         double from_string = atof(s.c_str());

         // if this ratio is large, then we've got problems
         if( fabs( from_string / this->data[0] ) > 3.0F ){

            // loop on the string, find the point, move it up one
            // don't act on the first character
            for(i=1; i < s.length(); i++){
               if(s[i] == '.'){
                  s[i] = s[i-1] ;
                  s[i-1] = '.' ;
                  break;
               }
            }

            from_string = atof(s.c_str());
            // if this ratio is large, then the string has not been fixed
            if( fabs( from_string / this->data[0] ) > 3.0F ){
               Double<T>::error("Re-rounding unsuccessful in large number fixed point trap.") ;
            }
         }
       }


       if (!fixed && !this->is_inf()) {
         /* Fill in exponent part */
         s += uppercase ? 'E' : 'e';
         append_expn(s, e);
       }
     }

     /* Fill in the blanks */
     int len = s.length();
     if (len < width) {
       int delta = width - len;
       if ((fmt & std::ios_base::internal) != 0) {
         if (sgn)
           s.insert(static_cast<std::string::size_type>(1), delta, fill);
         else
           s.insert(static_cast<std::string::size_type>(0), delta, fill);
       } else if ((fmt & std::ios_base::left) != 0) {
         s.append(delta, fill);
       } else {
         s.insert(static_cast<std::string::size_type>(0), delta, fill);
       }
     }

     return s;
   }

   __cuda_callable__
   inline void round_string(char *s, int precision, int *offset){
	/*
	 Input string must be all digits or errors will occur.
	 */

	int i;
	int D = precision ;

	/* Round, handle carry */
	  if (s[D-1] >= '5') {
	    s[D-2]++;

	    i = D-2;
	    while (i > 0 && s[i] > '9') {
	      s[i] -= 10;
	      s[--i]++;
	    }
	  }

	  /* If first digit is 10, shift everything. */
	  if (s[0] > '9') {
	    // e++; // don't modify exponent here
	    for (i = precision; i >= 2; i--) s[i] = s[i-1];
	    s[0] = '1';
	    s[1] = '0';

	    (*offset)++ ; // now offset needs to be increased by one
	    precision++ ;
	  }

	  s[precision] = 0; // add terminator for array
}

   template< typename T >
   void Double<T>::to_digits(char *s, int &expn, const int precision) const {
     const int D = precision + 1;  /* number of digits to compute */

     Double<T> r = abs(*this);
       /* exponent */
     int i;
     int d;

     if (data[0] == 0.0F) {
       /* this == 0.0 */
       expn = 0;
       for (i = 0; i < precision; i++) s[i] = '0';
       return;
     }

     /* First determine the (approximate) exponent. */
     int e = static_cast<int>(std::floor(std::log10(std::abs(data[0]))));

	   if constexpr (std::is_same_v<T, double>) {
	      if (e < -300) {
	         /*r *= Double<T>(10.0F) ^ 300; // *10^300
	         r /= Double<T>(10.0F) ^ (e + 300);*/
	         r = ldexp(r, 53);
	         r *= Double<T>(10.0F) ^ e;
	         r = ldexp(r, -53);
	      } else if (e > 300) {
	         r = ldexp(r, -53);
	         r /= Double<T>(10.0F) ^ e;
	         r = ldexp(r, 53);
	      } else {
	         r /= Double<T>(10.0F) ^ e;
	      }
	   } else if constexpr (std::is_same_v<T, float>) {
         if (e < -30) {
             /*r *= Double<T>(10.0F) ^ 15;      // *10^30
             r /= Double<T>(10.0F) ^ (e + 15);*/
            r = ldexp(r, 24);
            r *= Double<T>(10.0F) ^ e;
            r = ldexp(r, -24);
         } else if (e > 30) {
             r = ldexp(r, -24);               // Scale by 2^-24 (float precision)
             r /= Double<T>(10.0F) ^ e;
             r = ldexp(r, 24);                // Scale back by 2^24
         } else {
             r /= Double<T>(10.0F) ^ e;
         }
	   }

     /* Fix exponent if we are off by one */
     if (r >= 10.0F) {
       r /= 10.0F;
       ++e;
     } else if (r < 1.0F) {
       r *= 10.0F;
       --e;
     }

     if (r >= 10.0F || r < 1.0F) {
       Double<T>::error("(Double<T>::to_digits): can't compute exponent. exp ");
       return;
     }

     /* Extract the digits */
     for (i = 0; i < D; i++) {
       d = static_cast<int>(r[0]);
       r -= static_cast<T>(d);
       r *= 10.0F;

       s[i] = static_cast<char>(d + '0');
     }

     /* Fix out of range digits. */
     for (i = D-1; i > 0; i--) {
       if (s[i] < '0') {
         s[i-1]--;
         s[i] += 10;
       } else if (s[i] > '9') {
         s[i-1]++;
         s[i] -= 10;
       }
     }

     if (s[0] <= '0') {
       Double<T>::error("(Double<T>::to_digits): non-positive leading digit.");
       return;
     }

     /* Round, handle carry */
     if (s[D-1] >= '5') {
       s[D-2]++;

       i = D-2;
       while (i > 0 && s[i] > '9') {
         s[i] -= 10;
         s[--i]++;
       }
     }

     /* If first digit is 10, shift everything. */
     if (s[0] > '9') {
       ++e;
       for (i = precision; i >= 2; i--) s[i] = s[i-1];
       s[0] = '1';
       s[1] = '0';
     }

     s[precision] = 0;
     expn = e;
   }

   __cuda_callable__
   inline void append_expn(std::string &str, int expn) {
     int k;

     str += (expn < 0 ? '-' : '+');
     expn = std::abs(expn);

     if (expn >= 100) {
       k = (expn / 100);
       str += '0' + k;
       expn -= 100*k;
     }

     k = (expn / 10);
     str += '0' + k;
     expn -= 10*k;

     str += '0' + expn;
   }

   template< typename T >
   __cuda_callable__
     constexpr int Double<T>::get_default_precision() {
           if constexpr (std::is_same_v<T, float>)
               return 14;
           else if constexpr (std::is_same_v<T, double>)
               return 32;
           else
               return 6; // fallback for other types
       }

}  // namespace TNL::Arithmetics

#endif //TNL_Arithmetics_DOUBLE_HPP
