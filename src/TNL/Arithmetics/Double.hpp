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

namespace TNL::Arithmetics
{

	template< typename T >
   __cuda_callable__
	Double< T >::Double()
   {
   	zeroDouble( data );
	}

	template< typename T >
   __cuda_callable__
	Double< T >::Double( const Double< T >& other )
   {
   	data[ 0 ] = other.data[ 0 ];
   	data[ 1 ] = other.data[ 1 ];
   }

   /*template< typename T >
   __cuda_callable__
	Double< T >::Double( const T& value )
   {
   	data[ 0 ] = value;
   	data[ 1 ] = 0.0;
	}*/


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
   	data[ 1 ] = 0.0;
	}

	template< typename T >
   __cuda_callable__
    Double< T >::Double( float rhs)
   {

		if constexpr ( std::is_same< T, float >::value)
		{

			data[ 0 ] = rhs;
			data[ 1 ] = 0.0;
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
	   if constexpr ( std::is_same< T, float >::value)
	   {
	      float rhs_lo, rhs_hi;
	      split(rhs, rhs_hi, rhs_lo);
	      data[ 0 ] = rhs_hi;
	      data[ 1 ] = rhs_lo;
	   }
	   else
	   {
	      data[ 0 ] = static_cast<T>(rhs);
	      data[ 1 ] = 0.0;
	   }
	}

	template< typename T >
   __cuda_callable__
	Double< T >&
	Double< T >::operator=( const Double< T >& rhs )
   	{
  	 		data[ 0 ] = rhs.data[ 0 ];
 	  		data[ 1 ] = rhs.data[ 1 ];
	   	return *this;
		}

	/*template< typename T >
	template< typename U, typename std::enable_if_t<!std::is_same_v<U, T>, int>>
   __cuda_callable__
   Double< T >&
   Double< T >::operator=( const U rhs )
   {
		//special case when filling double-float with double
		if constexpr ( std::is_same< T, float >::value && std::is_same<U, double>::value){
			float rhs_lo, rhs_hi;
			split(rhs, rhs_hi, rhs_lo);
			data[ 0 ] = rhs_hi;
			data[ 1 ] = rhs_lo;
			return *this;
		}else{
			data[ 0 ] = static_cast<T>(rhs);
			data[ 1 ] = 0.0;
			return *this;
		}

   }*/

   /*template< typename T >
   inline Double< T >&
   Double< T >::operator=( const T& rhs)
   {
			data[ 0 ] = static_cast<T>(rhs);
			data[ 1 ] = 0.0;
			return *this;

	}*/


   template< typename T >
   inline Double< T >&
   Double< T >::operator=( const double rhs)
	{
	   if constexpr ( std::is_same< T, float >::value)
	   {
	      float rhs_lo, rhs_hi;
	      split(rhs, rhs_hi, rhs_lo);
	      data[ 0 ] = rhs_hi;
	      data[ 1 ] = rhs_lo;
	      return *this;
	   }
	   else
	   {
	      data[ 0 ] = static_cast<T>(rhs);
	      data[ 1 ] = 0.0;
	      return *this;
	   }
	}

	template< typename T >
   inline Double< T >&
   Double< T >::operator=( const float rhs)
	{

	      data[ 0 ] = rhs;
	      data[ 1 ] = 0.0;
	      return *this;

	}


   template< class T >
   __cuda_callable__
   T& Double< T >::operator[]( int idx )
   {
      return data[ idx ];
   }

   template< class T >
   __cuda_callable__
   const T& Double< T >::operator[]( int idx ) const
   {
      return data[ idx ];
   }

//--------------ADDS AND SUBS-------------

   template< class T >
   __cuda_callable__
   inline Double < T > &Double < T >::operator+=(const T& a)
   {
	      double s1, s2;
	      s1 = two_sum(data[0], a, s2);
	      s2 += data[1];
	      data[0] = quick_two_sum(s1, s2, data[1]);
	      return *this;
   }

   /* double-double += double-double */
   template< class T >
   __cuda_callable__
   inline Double < T > &Double < T >::operator+=(const Double < T > &a)
   {
	      #ifndef ARITHMETICS_IEEE_ADD
	         double s, e;
	         s = two_sum(this->data[0], a.data[0], e);
	         e += this->data[1];
	         e += a.data[1];
	         this->data[0] = quick_two_sum(s, e, this->data[1]);
	         return *this;
	      #else
	         double s1, s2, t1, t2;
	         s1 = two_sum(this->data[0], a.data[0], s2);
	         t1 = two_sum(this->data[1], a.data[1], t2);
	         s2 += t1;
	         s1 = quick_two_sum(s1, s2, s2);
	         s2 += t2;
	         this->data[0] = quick_two_sum(s1, s2, this->data[1]);
	         return *this;
	      #endif
	}

   template< class T >
   __cuda_callable__
   inline Double < T > Double<T>::add(T a, T b)
   {
      T s, e;
	   s = two_sum(a, b, e);
	   return Double < T > (s, e);
   }

   template< class T >
   __cuda_callable__
   inline Double < T > Double<T>::ieee_add(const Double< T > &a, const Double< T > &b)
   {
	   T s1, s2, t1, t2;

	   s1 = two_sum(a[0], b[0], s2);
	   t1 = two_sum(a[1], b[1], t2);
	   s2 += t1;
	   s1 = quick_two_sum(s1, s2, s2);
	   s2 += t2;
	   s1 = quick_two_sum(s1, s2, s2);
	   return Double < T > (s1, s2);
   }

   template< class T >
   __cuda_callable__
   inline Double< T > Double<T>::sloppy_add(const Double< T > &a, const Double< T > &b) {
	   T s, e;

	   s = two_sum(a[0], b[0], e);
	   e += (a[1] + b[1]);
	   s = quick_two_sum(s, e, e);
	   return Double < T > (s, e);
	}

   template< class T >
   __cuda_callable__
   inline Double< T > operator+(const Double< T > &a, T b) {
	   T s1, s2;
	   s1 = two_sum(a.data[0], b, s2);
	   s2 += a.data[1];
	   s1 = quick_two_sum(s1, s2, s2);
	   return Double< T >(s1, s2);
	}

	template<typename T, typename U, typename std::enable_if_t<!std::is_same_v<U, T>, int>>
   __cuda_callable__
   inline Double < T > operator+(const Double < T > &a, U b)
   {
   	if constexpr ( std::is_same< T, float >::value)
	   {
			Double<T> B, SUM;
			B = b;
			SUM = a + B;
			return SUM;
   	}
   	else
   	{
   		T s1, s2;
	   	s1 = two_sum(a.data[0], b, s2);
	   	s2 += a.data[1];
	   	s1 = quick_two_sum(s1, s2, s2);
	   	return Double< T >(s1, s2);
   	}
   }

   template< class T >
   __cuda_callable__
   inline Double< T > operator+(T a, const Double< T > &b) {
	   return (b + a);
	}

	 template<typename T, typename U, typename std::enable_if_t<!std::is_same_v<U, T>, int>>
   __cuda_callable__
   inline Double < T > operator+( U b, const Double < T > &a)
   {
		return (b+a);
   }

   template< class T >
   __cuda_callable__
   inline Double< T > operator+(const Double< T > &a, const Double< T > &b) {
	   #ifndef ARITHMETICS_IEEE_ADD
	   return Double< T >::sloppy_add(a, b);
	   #else
	   return Double< T >::ieee_add(a, b);
	   #endif
	}

	template< class T >
	Double<T>::operator T() const
{
   return data[ 0 ];
}


//----------------HELP FUNCTIONS------------------

   template< typename T >
   inline __cuda_callable__
   void zeroDouble( T* d ){

      d[0] = (T)0.0;
      d[1] = (T)0.0;

   }

   template< typename T , typename U >
   inline __cuda_callable__
   void split(T value, U& high, U& low)
    {

	      if constexpr ( std::is_same< T, double >::value)
	      {
	         U temp;
	         if (value> DOUBLE_SPLIT_THRESH || value< -DOUBLE_SPLIT_THRESH) {
	            value*= 3.7252902984619140625e-09;  // 2^-28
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
	      else if constexpr( std::is_same< T, float >::value)
	      {
	         U temp;
	         if (value> FLOAT_SPLIT_THRESH || value< -FLOAT_SPLIT_THRESH) {
	            value*= 1.220703125e-04;     // 2^-13
	            temp = FLOAT_SPLITTER * value;
	            high= temp - (temp - value);
	            low = value- high;
	            high*= 8192.0;          // 2^13
	            low *= 8192.0;          // 2^13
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
	      T a_hi, a_lo, b_hi, b_lo;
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
	      T hi, lo;
	      T q = a * a;
	      split(a, hi, lo);
	      err = ((hi * hi - q) + 2.0 * hi * lo) + lo * lo;
	      return q;
   }

   template< typename T >
   __cuda_callable__
   inline T nint(T d)
   {
	      if (d == std::floor(d))
	         return d;
	      return std::floor(d + 0.5);
   }

   template< typename T >
   __cuda_callable__
   inline T aint(T d)
   {
	      return (d >= 0.0) ? std::floor(d) : std::ceil(d);
   }



}  // namespace TNL::Arithmetics

#endif //TNL_Arithmetics_DOUBLE_HPP
